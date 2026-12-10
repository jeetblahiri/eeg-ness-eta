"""Download the vepiset recordings used by eta without the full 16.9 GB zip.

Lin N. et al., Scientific Data 12:229 (2025); Figshare doi:10.6084/m9.figshare.28069568 (v2), CC BY.
Reads the remote zip's central directory over HTTP range requests, writes the member list
(zip_index.tsv: the 4-s epoch file names carry each IED epoch's patient, sample range and region),
then fetches and inflates only the 84 continuous recordings (MAT_Files/*.mat, 11.4 GB) and
base_info.csv, checking every CRC. Restartable: complete files are skipped.

    python -I scripts/fetch_vepiset.py https://ndownloader.figshare.com/files/53623010 16917002806 ~/eeg_data/vepiset/MAT_Files

(Figshare refuses some download-manager user agents; a curl user agent is used.)
"""
import io, os, struct, sys, time, urllib.request, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
URL, SIZE, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
UA = {"User-Agent": "curl/8.7.1"}
def rng(a, b):
    for k in range(40):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}", **UA})
            with urllib.request.urlopen(req, timeout=300) as r:
                d = r.read()
            if len(d) == b - a + 1:
                return d
        except Exception:
            pass
        time.sleep(min(60, 2 * (k + 1)))
    raise RuntimeError(f"range {a}-{b} failed")
class HTTPFile(io.RawIOBase):
    pos = 0
    def seekable(s): return True
    def readable(s): return True
    def seek(s, off, whence=0):
        s.pos = off if whence == 0 else (s.pos + off if whence == 1 else SIZE + off); return s.pos
    def tell(s): return s.pos
    def readinto(s, b):
        n = min(len(b), SIZE - s.pos)
        if n <= 0: return 0
        d = rng(s.pos, s.pos + n - 1); b[:n] = d; s.pos += n; return n
z = zipfile.ZipFile(io.BufferedReader(HTTPFile(), buffer_size=1 << 20))
infos = z.infolist()
open(os.path.join(OUT, "..", "zip_index.tsv"), "w").write(
    "\n".join(f"{i.filename}\t{i.file_size}" for i in infos))
open(os.path.join(OUT, "base_info.csv"), "wb").write(z.read("opensource-dataset/MAT_Files/base_info.csv"))
mats = [i for i in infos if i.filename.endswith(".mat")]
CH = 16 << 20
jobs, parts = [], {}
for m in mats:
    dst = os.path.join(OUT, os.path.basename(m.filename))
    if os.path.exists(dst) and os.path.getsize(dst) == m.file_size:
        continue
    h = rng(m.header_offset, m.header_offset + 29)
    n, e = struct.unpack("<HH", h[26:30])
    start = m.header_offset + 30 + n + e
    parts[m.filename] = [None] * ((m.compress_size + CH - 1) // CH)
    for k, a in enumerate(range(start, start + m.compress_size, CH)):
        jobs.append((m, k, a, min(a + CH, start + m.compress_size) - 1))
print(f"{len(parts)} MAT members to fetch, {sum(m.compress_size for m in mats if m.filename in parts)/1e9:.2f} GB", flush=True)
t0, got, done = time.time(), 0, 0
def work(j):
    m, k, a, b = j
    return j, rng(a, b)
with ThreadPoolExecutor(16) as ex:
    for fut in as_completed([ex.submit(work, j) for j in jobs]):
        (m, k, a, b), d = fut.result()
        parts[m.filename][k] = d
        got += len(d)
        if all(p is not None for p in parts[m.filename]):
            raw = zlib.decompress(b"".join(parts[m.filename]), -15) if m.compress_type == 8 else b"".join(parts[m.filename])
            assert len(raw) == m.file_size and zlib.crc32(raw) == m.CRC, m.filename
            open(os.path.join(OUT, os.path.basename(m.filename)), "wb").write(raw)
            parts[m.filename] = []; done += 1
            print(f"{done}/{len(parts)} {os.path.basename(m.filename)}  {got/1e9:.2f} GB  {got/1e6/(time.time()-t0):.2f} MB/s", flush=True)
print("MATS_DONE", flush=True)
