"""Build the independent CPU sampling test with the same objects as llama-bench."""
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
tree = (Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent/'llama.cpp').resolve()
wd = tree/'build/tools/llama-bench'
link = shlex.split((wd/'CMakeFiles/llama-bench.dir/link.txt').read_text())
idx = link.index('CMakeFiles/llama-bench.dir/main.cpp.o')
link[idx:idx+1] = ['-std=c++17', '-UNDEBUG', '-I'+str(tree/'ggml/include'), '-I'+str(tree/'include'), str(here/'check-penalties.cpp')]
with tempfile.TemporaryDirectory() as d:
    exe = str(Path(d)/'check-penalties')
    link[link.index('-o')+1] = exe
    subprocess.run(link, cwd=wd, check=True)
    subprocess.run([exe], check=True)
