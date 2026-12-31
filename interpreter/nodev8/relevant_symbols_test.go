// Copyright The OpenTelemetry Authors
// SPDX-License-Identifier: Apache-2.0

package nodev8

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"reflect"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go.opentelemetry.io/ebpf-profiler/host"
	"go.opentelemetry.io/ebpf-profiler/interpreter"
	"go.opentelemetry.io/ebpf-profiler/libpf"
	"go.opentelemetry.io/ebpf-profiler/libpf/pfelf"
	"go.opentelemetry.io/ebpf-profiler/util"
)

type nopV8EbpfHandler struct{ interpreter.EbpfHandler }

func (nopV8EbpfHandler) UpdateInterpreterOffsets(uint16, host.FileID, []util.Range) error {
	return nil
}

type elfSymDef struct {
	name string
	// data, when non-nil, is placed in the file and the symbol value and size
	// are set to its virtual address and length.
	data  []byte
	value uint64
	size  uint64
}

type elfFixtureSpec struct {
	// dynSymbols creates a PT_DYNAMIC with a SysV DT_HASH, DT_SYMTAB and
	// DT_STRTAB table when non-empty.
	dynSymbols []elfSymDef
	// symtabSymbols adds a .symtab section containing the given symbols.
	// A nil slice omits the section; an empty non-nil slice adds an empty one.
	symtabSymbols []elfSymDef
	// brokenSymtab adds a .symtab section whose sh_link is out of range.
	brokenSymtab bool
}

type ehdr64 struct {
	Ident                      [16]byte
	Type, Machine              uint16
	Version                    uint32
	Entry, Phoff, Shoff        uint64
	Flags                      uint32
	Ehsize, Phentsize, Phnum   uint16
	Shentsize, Shnum, Shstrndx uint16
}

type phdr64 struct {
	Type, Flags                      uint32
	Off, Vaddr, Paddr, Filesz, Memsz uint64
	Align                            uint64
}

type shdr64 struct {
	Name, Type         uint32
	Flags              uint64
	Addr, Offset, Size uint64
	Link, Info         uint32
	Align, Entsize     uint64
}

type sym64 struct {
	Name        uint32
	Info, Other uint8
	Shndx       uint16
	Value, Size uint64
}

func appendU32(v uint32) []byte {
	b := make([]byte, 4)
	binary.LittleEndian.PutUint32(b, v)
	return b
}

func buildELF(t *testing.T, spec elfFixtureSpec) []byte {
	t.Helper()

	hasDyn := len(spec.dynSymbols) > 0
	phnum := 1
	if hasDyn {
		phnum++
	}
	headerSize := uint64(64 + phnum*56)

	var body bytes.Buffer
	place := func(data []byte) uint64 {
		off := headerSize + uint64(body.Len())
		body.Write(data)
		return off
	}

	type placedSym struct {
		name  string
		value uint64
		size  uint64
		info  byte
		shndx uint16
	}

	var dynSyms []placedSym
	for _, s := range spec.dynSymbols {
		value, size := s.value, s.size
		if s.data != nil {
			value = place(s.data)
			size = uint64(len(s.data))
		}
		dynSyms = append(dynSyms, placedSym{
			name: s.name, value: value, size: size,
			info: byte(elf.STB_GLOBAL)<<4 | byte(elf.STT_OBJECT), shndx: 1,
		})
	}

	var dynOff, dynSize uint64
	if hasDyn {
		// .dynstr
		dynstr := []byte{0}
		dynstrOffsets := make(map[string]uint32, len(dynSyms))
		for _, s := range dynSyms {
			dynstrOffsets[s.name] = uint32(len(dynstr))
			dynstr = append(dynstr, s.name...)
			dynstr = append(dynstr, 0)
		}
		dynstrAddr := place(dynstr)

		// .dynsym
		var dynsym bytes.Buffer
		require.NoError(t, binary.Write(&dynsym, binary.LittleEndian, sym64{}))
		for _, s := range dynSyms {
			require.NoError(t, binary.Write(&dynsym, binary.LittleEndian, sym64{
				Name:  dynstrOffsets[s.name],
				Info:  s.info,
				Other: 0,
				Shndx: s.shndx,
				Value: s.value,
				Size:  s.size,
			}))
		}
		dynsymAddr := place(dynsym.Bytes())

		// SysV hash table puts every symbol in a single bucket. The lookup
		// walks the chain until it finds the symbol or STN_UNDEF.
		numSyms := uint32(len(dynSyms) + 1)
		hash := make([]byte, 0, 8+4+4*int(numSyms))
		hash = binary.LittleEndian.AppendUint32(hash, 1) // nBucket
		hash = binary.LittleEndian.AppendUint32(hash, numSyms)
		if numSyms > 1 {
			hash = binary.LittleEndian.AppendUint32(hash, 1) // bucket[0]
		} else {
			hash = binary.LittleEndian.AppendUint32(hash, 0)
		}
		for i := uint32(0); i < numSyms; i++ {
			var next uint32
			if i+1 < numSyms {
				next = i + 1
			}
			hash = binary.LittleEndian.AppendUint32(hash, next)
		}
		hashAddr := place(hash)

		// PT_DYNAMIC entries.
		var dynamic bytes.Buffer
		for _, entry := range []struct {
			tag uint64
			val uint64
		}{
			{uint64(elf.DT_HASH), hashAddr},
			{uint64(elf.DT_STRTAB), dynstrAddr},
			{uint64(elf.DT_SYMTAB), dynsymAddr},
			{uint64(elf.DT_NULL), 0},
		} {
			require.NoError(t, binary.Write(&dynamic, binary.LittleEndian,
				struct{ tag, val uint64 }{entry.tag, entry.val}))
		}
		dynOff = place(dynamic.Bytes())
		dynSize = uint64(dynamic.Len())
	}

	type sectionInfo struct {
		name      string
		nameOff   uint32
		typ, link uint32
		off, size uint64
	}
	sections := []sectionInfo{{
		name: "", nameOff: 0, typ: uint32(elf.SHT_NULL),
	}}
	addSection := func(name string, typ uint32, link uint32, off, size uint64) {
		sections = append(sections, sectionInfo{
			name: name, nameOff: 0, typ: typ, link: link, off: off, size: size,
		})
	}

	var symtabOff, symtabSize, strtabOff, strtabSize uint64
	hasSymtab := spec.symtabSymbols != nil || spec.brokenSymtab
	if spec.symtabSymbols != nil {
		strtab := []byte{0}
		nameOffs := make(map[string]uint32, len(spec.symtabSymbols))
		for _, s := range spec.symtabSymbols {
			nameOffs[s.name] = uint32(len(strtab))
			strtab = append(strtab, s.name...)
			strtab = append(strtab, 0)
		}
		var symtab bytes.Buffer
		require.NoError(t, binary.Write(&symtab, binary.LittleEndian, sym64{}))
		for _, s := range spec.symtabSymbols {
			require.NoError(t, binary.Write(&symtab, binary.LittleEndian, sym64{
				Name:  nameOffs[s.name],
				Info:  byte(elf.STB_GLOBAL)<<4 | byte(elf.STT_OBJECT),
				Other: 0,
				Shndx: 1,
				Value: s.value,
				Size:  s.size,
			}))
		}
		strtabOff = place(strtab)
		strtabSize = uint64(len(strtab))
		symtabOff = place(symtab.Bytes())
		symtabSize = uint64(symtab.Len())
	} else if spec.brokenSymtab {
		symtabOff = place(make([]byte, 24))
		symtabSize = 24
	}

	// shstrtab
	shstrtab := []byte{0}
	shNameOffsets := map[string]uint32{"": 0}
	for _, name := range []string{".shstrtab", ".symtab", ".strtab"} {
		shNameOffsets[name] = uint32(len(shstrtab))
		shstrtab = append(shstrtab, name...)
		shstrtab = append(shstrtab, 0)
	}
	shstrtabOff := place(shstrtab)
	shstrtabSize := uint64(len(shstrtab))
	shstrndx := uint16(len(sections))
	addSection(".shstrtab", uint32(elf.SHT_STRTAB), 0, shstrtabOff, shstrtabSize)
	if hasSymtab {
		link := uint32(3) // .strtab section index when present
		if spec.brokenSymtab {
			link = 99
		}
		addSection(".symtab", uint32(elf.SHT_SYMTAB), link, symtabOff, symtabSize)
		if spec.symtabSymbols != nil {
			addSection(".strtab", uint32(elf.SHT_STRTAB), 0, strtabOff, strtabSize)
		}
	}
	for i := range sections {
		sections[i].nameOff = shNameOffsets[sections[i].name]
	}

	// Section headers.
	var shdrs bytes.Buffer
	for _, s := range sections {
		sh := shdr64{
			Name:    s.nameOff,
			Type:    s.typ,
			Flags:   0,
			Addr:    0,
			Offset:  s.off,
			Size:    s.size,
			Link:    s.link,
			Info:    0,
			Align:   8,
			Entsize: 0,
		}
		if s.typ == uint32(elf.SHT_SYMTAB) {
			sh.Entsize = 24
		}
		require.NoError(t, binary.Write(&shdrs, binary.LittleEndian, sh))
	}
	shoff := place(shdrs.Bytes())
	totalSize := headerSize + uint64(body.Len())

	var out bytes.Buffer
	hdr := ehdr64{
		Type:      uint16(elf.ET_DYN),
		Machine:   uint16(elf.EM_X86_64),
		Version:   uint32(elf.EV_CURRENT),
		Phoff:     64,
		Shoff:     shoff,
		Ehsize:    64,
		Phentsize: 56,
		Phnum:     uint16(phnum),
		Shentsize: 64,
		Shnum:     uint16(len(sections)),
		Shstrndx:  shstrndx,
	}
	copy(hdr.Ident[:], []byte{0x7f, 'E', 'L', 'F', 2, 1, 1, 0})
	require.NoError(t, binary.Write(&out, binary.LittleEndian, hdr))
	require.NoError(t, binary.Write(&out, binary.LittleEndian, phdr64{
		Type:   uint32(elf.PT_LOAD),
		Flags:  uint32(elf.PF_R | elf.PF_X),
		Off:    0,
		Vaddr:  0,
		Paddr:  0,
		Filesz: totalSize,
		Memsz:  totalSize,
		Align:  0x1000,
	}))
	if hasDyn {
		require.NoError(t, binary.Write(&out, binary.LittleEndian, phdr64{
			Type:   uint32(elf.PT_DYNAMIC),
			Flags:  uint32(elf.PF_R | elf.PF_W),
			Off:    dynOff,
			Vaddr:  dynOff,
			Paddr:  dynOff,
			Filesz: dynSize,
			Memsz:  dynSize,
			Align:  8,
		}))
	}
	require.Equal(t, int(headerSize), out.Len())
	out.Write(body.Bytes())
	return out.Bytes()
}

func openTestELF(t *testing.T, data []byte) *pfelf.File {
	t.Helper()
	ef, err := pfelf.NewFile(bytes.NewReader(data), 0, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = ef.Close() })
	return ef
}

func TestLookupRelevantSymbolsMissingSymtab(t *testing.T) {
	// A stripped Node binary has neither the relevant dynamic symbols nor a
	// .symtab. This must not fail: the symbols are optional for loading.
	ef := openTestELF(t, buildELF(t, elfFixtureSpec{}))
	syms, err := lookupRelevantSymbols(ef)
	require.NoError(t, err)
	assert.Nil(t, syms.DefaultSnapshotBlob)
	assert.Nil(t, syms.BytecodeSizes)
	assert.Nil(t, syms.JSDispatchTableAddress)
	assert.Nil(t, syms.DefaultIsolateGroup)
}

func TestLookupRelevantSymbolsFromSymtab(t *testing.T) {
	ef := openTestELF(t, buildELF(t, elfFixtureSpec{
		symtabSymbols: []elfSymDef{
			{name: "_ZN2v88internal8Snapshot19DefaultSnapshotBlobEv", value: 0x1000, size: 8},
			{name: "_ZN2v88internal11interpreter9Bytecodes14kBytecodeSizesE", value: 0x2000, size: 3},
			{name: "_ZN2v88internal17ExternalReference25js_dispatch_table_addressEv", value: 0x3000, size: 8},
			{name: "_ZN2v88internal12IsolateGroup22default_isolate_group_E", value: 0x4000, size: 8},
		},
	}))
	syms, err := lookupRelevantSymbols(ef)
	require.NoError(t, err)
	require.NotNil(t, syms.DefaultSnapshotBlob)
	assert.Equal(t, libpf.SymbolValue(0x1000), syms.DefaultSnapshotBlob.Address)
	require.NotNil(t, syms.BytecodeSizes)
	assert.Equal(t, libpf.SymbolValue(0x2000), syms.BytecodeSizes.Address)
	require.NotNil(t, syms.JSDispatchTableAddress)
	assert.Equal(t, libpf.SymbolValue(0x3000), syms.JSDispatchTableAddress.Address)
	require.NotNil(t, syms.DefaultIsolateGroup)
	assert.Equal(t, libpf.SymbolValue(0x4000), syms.DefaultIsolateGroup.Address)
}

func TestLookupRelevantSymbolsOptionalAbsent(t *testing.T) {
	ef := openTestELF(t, buildELF(t, elfFixtureSpec{
		symtabSymbols: []elfSymDef{
			{name: "_ZN2v88internal8Snapshot19DefaultSnapshotBlobEv", value: 0x1000, size: 8},
			{name: "_ZN2v88internal11interpreter9Bytecodes14kBytecodeSizesE", value: 0x2000, size: 3},
		},
	}))
	syms, err := lookupRelevantSymbols(ef)
	require.NoError(t, err)
	require.NotNil(t, syms.DefaultSnapshotBlob)
	require.NotNil(t, syms.BytecodeSizes)
	assert.Nil(t, syms.JSDispatchTableAddress)
	assert.Nil(t, syms.DefaultIsolateGroup)
}

func TestLookupRelevantSymbolsSymtabError(t *testing.T) {
	// A malformed .symtab is a real error and must not be swallowed together
	// with the missing section case.
	ef := openTestELF(t, buildELF(t, elfFixtureSpec{brokenSymtab: true}))
	_, err := lookupRelevantSymbols(ef)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "failed to read .symtab strtab")
}

func v8IntrospectionSymbols(t *testing.T) []elfSymDef {
	t.Helper()
	overrides := map[string]uint32{
		"v8dbg_HeapObjectTagMask":      3,
		"v8dbg_HeapObjectTag":          1,
		"v8dbg_SmiTagMask":             1,
		"v8dbg_SmiShiftSize":           31,
		"v8dbg_off_fp_function":        0xf8,
		"v8dbg_off_fp_context":         0xf0,
		"v8dbg_off_fp_bytecode_offset": 0xe0,
	}
	vmField, ok := reflect.TypeOf((*v8Data)(nil)).Elem().FieldByName("vmStructs")
	require.True(t, ok)
	vmType := vmField.Type
	seen := map[string]bool{}
	var out []elfSymDef
	add := func(name string, value uint32) {
		if seen[name] {
			return
		}
		seen[name] = true
		if v, ok := overrides[name]; ok {
			value = v
		}
		out = append(out, elfSymDef{name: name, data: appendU32(value)})
	}
	for i := 0; i < vmType.NumField(); i++ {
		classType := vmType.Field(i)
		className := classType.Name
		prefix := "v8dbg_"
		if nameTag, ok := classType.Tag.Lookup("name"); ok {
			className = nameTag
			if nameTag != "" {
				prefix += className + "_"
			}
		} else {
			prefix += "class_" + className + "__"
		}
		for j := 0; j < classType.Type.NumField(); j++ {
			memberType := classType.Type.Field(j)
			if _, ok := memberType.Tag.Lookup("zero"); ok {
				continue
			}
			memberName := memberType.Name
			if nameTag, ok := memberType.Tag.Lookup("name"); ok {
				memberName = nameTag
			}
			for _, n := range strings.Split(memberName, ",") {
				if memberType.Type.Kind() == reflect.Bool {
					add("v8dbg_parent_"+className+"__"+memberName, 1)
				} else {
					add(prefix+n, 1)
				}
			}
		}
	}
	return out
}

func v8LoaderSymbols(t *testing.T, includeRequired bool) []elfSymDef {
	t.Helper()
	syms := []elfSymDef{
		{name: "_ZN2v88internal7Version6major_E", data: appendU32(13)},
		{name: "_ZN2v88internal7Version6minor_E", data: appendU32(6)},
		{name: "_ZN2v88internal7Version6build_E", data: appendU32(233)},
	}
	syms = append(syms, v8IntrospectionSymbols(t)...)
	if includeRequired {
		syms = append(syms,
			elfSymDef{
				name: "_ZN2v88internal8Snapshot19DefaultSnapshotBlobEv",
				data: appendU32(0),
			},
			elfSymDef{
				name: "_ZN2v88internal11interpreter9Bytecodes14kBytecodeSizesE",
				data: []byte{1, 1, 1},
			},
		)
	}
	return syms
}

func loaderInfo(t *testing.T, data []byte) (*interpreter.LoaderInfo, *pfelf.Reference) {
	t.Helper()
	ref := pfelf.NewReferenceWithOpenFunc("node", nil, func() (*pfelf.File, error) {
		return pfelf.NewFile(bytes.NewReader(data), 0, false)
	})
	t.Cleanup(ref.Close)
	return interpreter.NewLoaderInfo(0, ref, nil), ref
}

func TestLoaderWithoutSymtab(t *testing.T) {
	data := buildELF(t, elfFixtureSpec{
		dynSymbols: v8LoaderSymbols(t, false),
	})
	info, _ := loaderInfo(t, data)
	dataLoader, err := GetLoader(Config{}).Load(nopV8EbpfHandler{}, info)
	require.NoError(t, err)
	v8d, ok := dataLoader.(*v8Data)
	require.True(t, ok)
	assert.Equal(t, v8Ver(13, 6, 233), v8d.version)
	assert.Nil(t, v8d.bytecodeSizes)
	assert.Zero(t, v8d.snapshotRange.Start)
	assert.False(t, v8d.leaptiering)
}

func TestLoaderOptionalSymbolsAbsentDoesNotScanSymtab(t *testing.T) {
	// The leaptiering symbols are optional. Their absence must not cause a
	// .symtab scan, so a broken .symtab does not prevent loading when the
	// required symbols are present in .dynsym.
	data := buildELF(t, elfFixtureSpec{
		dynSymbols:   v8LoaderSymbols(t, true),
		brokenSymtab: true,
	})
	info, _ := loaderInfo(t, data)
	dataLoader, err := GetLoader(Config{}).Load(nopV8EbpfHandler{}, info)
	require.NoError(t, err)
	v8d, ok := dataLoader.(*v8Data)
	require.True(t, ok)
	assert.Equal(t, []byte{1, 1, 1}, v8d.bytecodeSizes)
	assert.False(t, v8d.leaptiering)
}

func TestLoaderSymtabErrorPropagates(t *testing.T) {
	data := buildELF(t, elfFixtureSpec{
		dynSymbols:   v8LoaderSymbols(t, false),
		brokenSymtab: true,
	})
	info, _ := loaderInfo(t, data)
	dataLoader, err := GetLoader(Config{}).Load(nopV8EbpfHandler{}, info)
	require.Error(t, err)
	assert.Nil(t, dataLoader)
	assert.Contains(t, err.Error(), "failed to read .symtab strtab")
}
