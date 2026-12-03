"""Execute a notebook with this project's Python kernel and persist real outputs."""
import os
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[1]
os.environ['JUPYTER_PATH']=str(ROOT/'.venv/share/jupyter')
path=Path(sys.argv[1]).resolve()
nb=nbformat.read(path,as_version=4)
nb.metadata.kernelspec={'display_name':'DS340 project (.venv)','language':'python','name':'ds340'}
client=NotebookClient(nb,timeout=1800,kernel_name='ds340',resources={'metadata':{'path':str(ROOT)}})
try:
    client.execute()
finally:
    nbformat.write(nb,path)
print('Executed',path)
