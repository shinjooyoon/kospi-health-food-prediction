# Practice 4 실행 안내

## 1. 준비된 프로젝트 파일

프로젝트 루트에는 다음 파일이 미리 포함되어 있습니다.

```text
practice4_sales_analysis.py
main_check.py
generate_data.py
requirements.txt
README.md
.gitignore
```

`requirements.txt`를 새로 만들 필요가 없습니다.

## 2. 가상환경과 패키지 설치

### macOS 또는 Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 3. 실행

```bash
python practice4_sales_analysis.py
python main_check.py
```

실습 데이터는 `data/sales_100k.csv`에서 읽습니다.
포함된 데이터는 실행 검증을 위해 만든 합성 데이터입니다.
