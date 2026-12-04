# Flash-flood 


## Run locally
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                                      # http://localhost:5000
```
First run trains the model (~20 s) and saves `models/flood_risk_model.joblib`.
Retrain any time: `python model_service.py`

## Structure
```
app.py            routes + /api/predict
model_service.py  cleaning, training, prediction (same as notebook)
templates/        base, index (predictor), insights, about
static/css|js     style.css, app.js
data/             Nepal_Disaster_RAW_Uncleaned_Dataset_v3.xlsx
```

## Deploy on AWS EC2 (Ubuntu 22.04)
Open ports 22 and 80 in the instance security group, then:
```bash
sudo apt update && sudo apt install -y python3-venv nginx
git clone <your-repo> flood_flask && cd flood_flask      # or scp the folder
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python model_service.py                                   # train once on the server
```
Run as a service, `/etc/systemd/system/floodwatch.service`:
```ini
[Unit]
Description=FloodWatch
After=network.target
[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/flood_flask
ExecStart=/home/ubuntu/flood_flask/venv/bin/gunicorn wsgi:app --bind 127.0.0.1:8000 --workers 2
Restart=always
[Install]
WantedBy=multi-user.target
```
Nginx, `/etc/nginx/sites-available/floodwatch`:
```nginx
server { listen 80; server_name _;
  location / { proxy_pass http://127.0.0.1:8000; proxy_set_header Host $host; proxy_set_header X-Real-IP $remote_addr; } }
```
```bash
sudo systemctl enable --now floodwatch
sudo ln -s /etc/nginx/sites-available/floodwatch /etc/nginx/sites-enabled/ && sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl restart nginx
```
Visit `http://<EC2-public-IP>`. For HTTPS: `sudo apt install certbot python3-certbot-nginx && sudo certbot --nginx`.

## Note
Academic prototype. Data covers one day, so do not use for real evacuation decisions.
