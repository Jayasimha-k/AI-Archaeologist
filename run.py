from backend.app import app

if __name__ == "__main__":
    print("RL Memory System starting at http://127.0.0.1:5001")
    print("   Open http://127.0.0.1:5001 in your browser")
    app.run(debug=False, port=5001)