"""
setup.py
---------
One-time setup: installs dependencies, trains model, optionally seeds DB.
Run: python setup.py
"""
import subprocess, sys, os

ROOT = os.path.dirname(os.path.abspath(__file__))

def run(cmd, **kwargs):
    print(f"\n▶ {cmd}")
    result = subprocess.run(cmd, shell=True, cwd=ROOT, **kwargs)
    if result.returncode != 0:
        print(f"  ⚠️  Command exited with code {result.returncode}")
    return result.returncode

def main():
    print("=" * 60)
    print("  BiogasAI — Setup Script")
    print("=" * 60)

    # 1. Install dependencies
    print("\n[1/3] Installing Python dependencies …")
    run(f"{sys.executable} -m pip install -r requirements.txt -q")

    # 2. Train model
    print("\n[2/3] Training ML model …")
    rc = run(f"{sys.executable} models/train_model.py")
    if rc == 0:
        print("  ✅ Model trained and saved to models/")

    # 3. Done
    print("\n[3/3] Setup complete!")
    print("""
  ─────────────────────────────────────────────
  To run the app:

    streamlit run frontend/app.py

  To run the API (optional):

    uvicorn backend.api:app --reload

  To configure MongoDB:

    cp .env.example .env
    # Edit .env with your Atlas URI
  ─────────────────────────────────────────────
""")

if __name__ == "__main__":
    main()
