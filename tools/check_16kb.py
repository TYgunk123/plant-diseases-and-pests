"""Check ELF LOAD alignment and APK offsets of 64-bit native libraries."""
import struct
import sys
import zipfile

failures = []
with zipfile.ZipFile(sys.argv[1]) as apk, open(sys.argv[1], "rb") as raw:
    for entry in apk.infolist():
        if not entry.filename.startswith(("lib/arm64-v8a/", "lib/x86_64/")) or not entry.filename.endswith(".so"):
            continue
        data = apk.read(entry)
        if data[:5] != b"\x7fELF\x02" or data[5] != 1:
            failures.append(entry.filename + " unsupported ELF")
            continue
        phoff = struct.unpack_from("<Q", data, 32)[0]
        entsize, count = struct.unpack_from("<HH", data, 54)
        aligns = []
        for i in range(count):
            kind, flags, offset, vaddr, _, _, _, align = struct.unpack_from("<IIQQQQQQ", data, phoff + i * entsize)
            if kind == 1:
                aligns.append(align)
                if align < 16384 or (vaddr - offset) % 16384:
                    failures.append(entry.filename + " LOAD alignment")
        if entry.compress_type == zipfile.ZIP_STORED:
            raw.seek(entry.header_offset + 26)
            name_len, extra_len = struct.unpack("<HH", raw.read(4))
            if (entry.header_offset + 30 + name_len + extra_len) % 16384:
                failures.append(entry.filename + " ZIP alignment")
        print(entry.filename, "LOAD", [hex(a) for a in aligns])
for failure in failures:
    print("FAIL", failure)
sys.exit(bool(failures))
