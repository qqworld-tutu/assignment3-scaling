import requests

url = "http://localhost:8000/previous_runs"
params = {
    "api_key": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIbWebGgO5g14QhafSqnoPTkjnPS83qrMWDd1HlhjDbm 2300010617@stu.pku.edu.cn"
}

response = requests.get(url, params=params)
print(response.json())