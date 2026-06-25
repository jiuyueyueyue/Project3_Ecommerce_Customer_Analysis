"""
PythonAnywhere WSGI — AIoT 电商智能客服作品集

部署步骤:
1. 登录 https://www.pythonanywhere.com
2. Web -> Add a new app -> Manual configuration -> Python 3.10
3. 在 Files 标签上传整个项目或从 GitHub clone
4. WSGI 配置: 将本文件内容粘贴到 WSGI configuration file
5. 设置 Static files:
   - URL: /static/
   - Path: /home/<username>/Project3_Ecommerce_Customer_Analysis/Portfolio_Web/static/
6. 打开 Bash console 运行:
   pip install --user -r ~/Project3_Ecommerce_Customer_Analysis/Portfolio_Web/requirements.txt
7. 重载应用
"""

import sys
from pathlib import Path

USERNAME = "your_username"  # 改成你的 PythonAnywhere 用户名
PROJECT_DIR = f"/home/{USERNAME}/Project3_Ecommerce_Customer_Analysis/Portfolio_Web"

if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from app import app as application
