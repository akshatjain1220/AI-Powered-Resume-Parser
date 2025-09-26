from ai_resumeparser import parse_resume

from flask import Flask, request, send_file, render_template
import os
import pandas as pd

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_files():
    files = request.files.getlist("resumes")
    results = []
    for f in files:
        path = os.path.join(UPLOAD_FOLDER, f.filename)
        f.save(path)
        results.append(parse_resume(path))
    
    df = pd.DataFrame(results)
    csv_path = os.path.join(UPLOAD_FOLDER, "parsed_resumes.csv")
    df.to_csv(csv_path, index=False)
    
    return send_file(csv_path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
