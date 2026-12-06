"""Write pilot/kaggle_resume.ipynb: one unattended Kaggle commit that resumes the pilot.

    python tools/make_kaggle_nb.py pilot/kaggle_resume.ipynb
"""
import json
import sys

MD0 = """# Pilot resume: one unattended run (Save Version -> Save & Run All)

Inputs: one dataset holding the pilot scripts (`pilot_kaggle.zip`) and the previous session's `results.zip`
(the previous version's Output, downloaded with Download All). Both may be extracted by Kaggle or left zipped.
Jobs and their order are in `run_queue.py` (`JOBS`); finished outputs are skipped. Session 4 starts with
experiment 1 (`12_forced_closure.py`, report in `results/x1/report.md`).
Settings: **GPU T4 x2**, **Internet on**. A single T4 also works (jobs run one at a time); a P100 cannot run
vLLM, so the first cell stops within minutes if Kaggle assigns one. Everything is kept in `/kaggle/working/results` (and `results.zip`).
Kaggle's 12 h limit: jobs still running at 11.2 h are stopped, and every finished answer is already saved.
To continue, add this version's Output as an input to a new version and run it again."""

C1 = r'''import glob, os, shutil, subprocess, time, zipfile
T0 = time.time()
W, R = '/tmp/pilot', '/kaggle/working/results'

def sh(cmd, tail=3000):
    print('$', cmd, flush=True)
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout[-tail:], flush=True)
    if r.returncode:
        raise RuntimeError(f'failed ({r.returncode}): {cmd}')

# 1. Scripts: the copy that has run_queue.py
# A previous run's output also holds a (possibly older) copy of the scripts: use the newest version.
def script_version(d):
    g = open(f'{d}/08_generate.py', encoding='utf-8').read()
    return (('resuming:' in g) + ('--min-left-h' in open(f'{d}/run_queue.py', encoding='utf-8').read())
            + os.path.exists(f'{d}/12_forced_closure.py'))
srcs = sorted((os.path.dirname(p) for p in glob.glob('/kaggle/input/**/run_queue.py', recursive=True)),
              key=script_version, reverse=True)
assert srcs and script_version(srcs[0]) == 3, 'Add the dataset with the updated pilot scripts as input'
shutil.copytree(srcs[0], '/kaggle/working/pilot', dirs_exist_ok=True)
os.chdir('/kaggle/working/pilot')
print('scripts from', srcs[0])

# 2. Previous results: results/ and pilot/data from results.zip / run1.zip (Kaggle usually extracts uploaded zips).
#    Unextracted zips go to /tmp so they are not copied into this version's Output.
def find_restore_root():
    hits = glob.glob('/kaggle/input/**/results/masks/maxrank.json', recursive=True)
    if hits:
        return os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
    for z in glob.glob('/kaggle/input/**/run1*.zip', recursive=True) + glob.glob('/kaggle/input/**/results*.zip', recursive=True):
        zipfile.ZipFile(z).extractall('/tmp/restore')
        hits = glob.glob('/tmp/restore/**/results/masks/maxrank.json', recursive=True)
        if hits:
            return os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
    return None

root = find_restore_root()
print('restore root:', root)
if root:
    if os.path.isdir(f'{root}/results'):
        shutil.copytree(f'{root}/results', R, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('graded', 'logs', 'analysis.*'))
    if os.path.isdir(f'{root}/pilot/data'):
        shutil.copytree(f'{root}/pilot/data', 'data', dirs_exist_ok=True)
# Loose generation files uploaded on their own (e.g. dense__c3__math_dev.jsonl)
os.makedirs(f'{R}/gen', exist_ok=True)
for p in glob.glob('/kaggle/input/**/*__*__*.json*', recursive=True):
    if '/graded/' not in p and not os.path.exists(f'{R}/gen/{os.path.basename(p)}'):
        shutil.copy(p, f'{R}/gen/')
print('gen files:', sorted(os.listdir(f'{R}/gen')))
print('data files:', sorted(os.listdir('data')) if os.path.isdir('data') else 'none (will rebuild)')
print('masks:', sorted(os.listdir(f'{R}/masks')) if os.path.isdir(f'{R}/masks') else 'none (will rebuild)')

# 3. Environment: same vLLM as the first session so all arms share one software stack
sh('pip install -q vllm==0.34.0 math-verify', tail=1500)
os.environ.update(PILOT_WORK=W, PILOT_RESULTS=R, DTYPE='float16',
                  LIBRARY_PATH='/usr/local/nvidia/lib64:' + os.environ.get('LIBRARY_PATH', ''))
sh('python -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.cuda.device_count())"')

# 4. GPUs, checked in a subprocess so this kernel holds no GPU memory. vLLM needs compute capability 7.0+
#    (T4 = 7.5, P100 = 6.0). The queue uses every GPU there is: two T4s, or one.
import json
q = ('import json, torch; print(json.dumps([[torch.cuda.get_device_name(i), *torch.cuda.get_device_capability(i)]'
     ' for i in range(torch.cuda.device_count())]))')
gpu_list = json.loads(subprocess.run(['python', '-c', q], capture_output=True, text=True).stdout.strip().splitlines()[-1])
print('GPUs:', gpu_list)
assert gpu_list and min((g[1], g[2]) for g in gpu_list) >= (7, 0),     'No GPU that vLLM can use (needs T4 x2 or T4; P100 is too old). Stop this version and choose GPU T4 x2.'
GPUS = ' '.join(str(i) for i in range(len(gpu_list)))'''

C2 = r'''# Prep: checkpoints, edit, data/masks only if not restored, dense references
sh('python 01_fetch.py')
sh('python 02_extract_edit.py')
import json
assert json.load(open(f'{R}/edit_meta.json'))['total_changed_entries'] == 130188, 'unexpected edit'
if not os.path.exists('data/math_dev.jsonl'):
    sh('python 03_build_data.py --facts-dev 1000')
if not os.path.exists(f'{R}/masks/maxrank.json'):
    sh('python 04_score_channels.py')
    sh('python 05_make_masks.py')
for name, flags in [('dense', ''), ('dense_edit', '--edit real'), ('dense_sham', '--edit sham')]:
    if not os.path.exists(f'{W}/arms/{name}/model.safetensors'):
        sh(f'python 06_build_arm.py --name {name} {flags}')
print(f'prep done after {(time.time() - T0) / 3600:.2f} h')'''

C3 = r'''# All remaining jobs on every GPU found in the first cell (GPUS). Per-job logs: results/logs/*.log
# Running jobs are stopped at 11.2 h; every finished draw is already saved and resumes next run.
!python run_queue.py --t0 {T0} --deadline-h 11.2 --gpus {GPUS}'''

C4 = r'''sh('python 11_analyze.py')
try:
    sh('python 13_x1_report.py', tail=8000)
except RuntimeError as e:
    print('experiment 1 report not written:', e)
sh(f'grep -h "acc=" {R}/logs/*.log | sort -u', tail=6000)
print(open(f'{R}/analysis.md').read()[:8000])
sh('cd /kaggle/working && zip -qr results.zip results && ls -lh results.zip')
print(f'total {(time.time() - T0) / 3600:.2f} h')'''


def code(src):
    return dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src.splitlines(True))


nb = dict(nbformat=4, nbformat_minor=5,
          metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                        language_info=dict(name="python")),
          cells=[dict(cell_type="markdown", metadata={}, source=MD0.splitlines(True)),
                 code(C1), code(C2), code(C3), code(C4)])
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    json.dump(nb, f, indent=1)
print("wrote", sys.argv[1])
