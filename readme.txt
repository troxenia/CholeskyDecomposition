python -m venv venv
venv\Scripts\activate

python -m pip install --upgrade pip

pip install django==5.0.3
pip install django-ninja==1.1.0
pip install numpy==1.26.4
pip install scipy==1.13.0
pip install uvicorn[standard]==0.29.0
pip install python-multipart==0.0.9

pip freeze > requirements.txt

docker compose build