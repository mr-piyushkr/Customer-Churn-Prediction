@echo off
call venv\Scripts\activate.bat
pip install openpyxl
streamlit run app.py
