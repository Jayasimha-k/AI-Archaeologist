import os
from backend.app import app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"RL Memory System starting at http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)