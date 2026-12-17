#!/bin/bash
cd ~/AIALGVF
source venv/bin/activate
if pgrep -f jupyter-notebook > /dev/null; then
  echo "Jupyter sudah berjalan"
else
  nohup jupyter notebook --no-browser --ip=127.0.0.1 --port=8888 > jupyter.log 2>&1 &
  sleep 8
  echo "Jupyter dijalankan"
fi
