"""Memory-map an array stored uncompressed inside an .npz (np.savez)."""
import zipfile, numpy as np
def npz_memmap(path, key):
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(key + '.npy'); assert info.compress_type == 0
    with open(path, 'rb') as f:
        f.seek(info.header_offset); h = f.read(30)
        n, m = int.from_bytes(h[26:28], 'little'), int.from_bytes(h[28:30], 'little')
        f.seek(info.header_offset + 30 + n + m)
        ver = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, ver)
        off = f.tell()
    return np.memmap(path, dtype=dtype, mode='r', offset=off, shape=shape, order='F' if fortran else 'C')
