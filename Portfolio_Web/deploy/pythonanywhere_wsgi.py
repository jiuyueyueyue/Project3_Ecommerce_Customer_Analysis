"""
PythonAnywhere WSGI 配置文件

在 PythonAnywhere Web 控制台中:
  源码目录: /home/<username>/Portfolio_Web
  WSGI 配置: 指向本文件

使用方式:
  将此文件内容复制到 PythonAnywhere 提供的 WSGI 配置位置，
  或直接指向 /home/<username>/Portfolio_Web/deploy/pythonanywhere_wsgi.py
"""

import sys
from pathlib import Path

# 将项目目录加入 Python 路径
project_home = str(Path(__file__).resolve().parent.parent)
if project_home not in sys.path:
    sys.path.insert(0, project_home)

# 同时将三个子项目路径加入（PythonAnywhere 需要显式添加）
parent = str(Path(project_home).parent)
sys.path.insert(0, parent)

from app import app as application  # noqa: E402
