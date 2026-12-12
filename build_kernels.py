"""Compile src/sieve.cu to build/sieve.ptx with NVRTC (no Visual Studio needed). Targets Turing and newer."""
import ctypes as C, glob, os, re
root = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1")
dlls = [d for d in glob.glob(root + r"\bin\**\nvrtc64_*_0.dll", recursive=True) if "builtins" not in d]
os.add_dll_directory(os.path.dirname(dlls[0])); rt = C.CDLL(dlls[0])
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "src", "sieve.cu"), encoding="utf8").read().encode()
prog = C.c_void_p()
assert rt.nvrtcCreateProgram(C.byref(prog), src, b"sieve.cu", 0, None, None) == 0
opts = [b"--gpu-architecture=compute_75", b"--std=c++17"]
rc = rt.nvrtcCompileProgram(prog, len(opts), (C.c_char_p * len(opts))(*opts))
n = C.c_size_t(); rt.nvrtcGetProgramLogSize(prog, C.byref(n)); log = C.create_string_buffer(n.value); rt.nvrtcGetProgramLog(prog, log)
print(log.value.decode().strip())
assert rc == 0, "compile failed"
rt.nvrtcGetPTXSize(prog, C.byref(n)); ptx = C.create_string_buffer(n.value); rt.nvrtcGetPTX(prog, ptx)
t = ptx.value.decode()
print("native PTX", re.search(r"\.version (\S+)", t)[1])
t = re.sub(r"\.version \S+", ".version 8.0", t, count=1)  # nothing here needs newer PTX; keeps CUDA 12 drivers happy
open(os.path.join(here, "build", "sieve.ptx"), "w", newline="\n").write(t)
print("wrote build/sieve.ptx", len(t))
