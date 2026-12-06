# Inside Airbnb London

Ноутбук [01_training.ipynb](01_training.ipynb) обучает модель оценки цены за ночь в фунтах стерлингов. Он читает учебный CSV напрямую из Yandex Object Storage и выводит MAE, RMSE и R² на отложенной выборке.

## Запуск в Windows PowerShell

Из корня репозитория установите зависимости и передайте статический ключ S3 через переменные окружения текущего сеанса. Введите ID ключа (`KEY_ID`) и его секретную часть (`ACCESS_KEY` из материалов семинара).

```powershell
python -m pip install jupyterlab boto3 pandas scikit-learn
$env:AWS_ACCESS_KEY_ID = Read-Host 'ID статического ключа S3'
$s3Secret = Read-Host 'Секретный ключ S3' -AsSecureString
$env:AWS_SECRET_ACCESS_KEY = [System.Net.NetworkCredential]::new('', $s3Secret).Password
Remove-Variable s3Secret
```

Ноутбук использует `s3://mlops26-course-bucket/prepared/train.csv` из семинара, endpoint `https://storage.yandexcloud.net` и регион `ru-central1`. Если вам выдали другой путь к CSV, задайте `S3_BUCKET` и `S3_KEY`. Endpoint и регион можно переопределить через `S3_ENDPOINT_URL` и `AWS_DEFAULT_REGION`.

В том же сеансе PowerShell запустите JupyterLab, откройте `01_training.ipynb` и выполните все ячейки сверху вниз.

```powershell
python -m jupyterlab 01_training.ipynb
```
