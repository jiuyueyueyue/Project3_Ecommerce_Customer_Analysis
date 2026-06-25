"""
PythonAnywhere WSGI - AIoT E-Commerce Portfolio
Username: jiuyueyueyue

Setup:
1. Login pythonanywhere.com
2. Web -> Add app -> Manual -> Python 3.10
3. Bash: git clone https://github.com/jiuyueyueyue/Project3_Ecommerce_Customer_Analysis.git
4. WSGI file: paste this content
5. Static files: URL=/static/ Path=/home/jiuyueyueyue/Project3_Ecommerce_Customer_Analysis/Portfolio_Web/static/
6. Bash: pip install --user -r ~/Project3_Ecommerce_Customer_Analysis/Portfolio_Web/requirements.txt
7. Reload
"""
import sys
USERNAME = "jiuyueyueyue"
PROJECT_DIR = "/home/" + USERNAME + "/Project3_Ecommerce_Customer_Analysis/Portfolio_Web"
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
from app import app as application
