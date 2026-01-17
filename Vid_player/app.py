from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import os 
import threading
from processor import process_video

app = Flask(__name__) 

UPLOAD_FOLDER = 'static/videos'
ALLOWED_EXTENSIONS = {'mp4', 'mkv', 'mov', 'avi', 'wav'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024  # Allow up to 1 Gigabyte

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def background_processing(file_path):
    print(f"Background thread started for: {file_path}")
    success = process_video(file_path)
    if success:
        print(f"Processing complete for: {file_path}")
    else:
        print(f"Processing failed for: {file_path}")

@app.route('/')
def index():
    files = os.listdir(app.config['UPLOAD_FOLDER'])
    videos = [f for f in files if allowed_file(f)]
    return render_template('index.html', videos=videos)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(request.url)
    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return redirect(request.url)
    
    if file:
        filename = file.filename
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)

        thread = threading.Thread(target=background_processing, args=(save_path,))
        thread.daemon = True
        thread.start()

        return redirect(url_for('index'))
    
@app.route('/player/<filename>')
def player(filename):
    # Check if a JSON label file exists for this video
    base_name = os.path.splitext(filename)[0]
    label_file = base_name + ".json"
    has_labels = os.path.exists(os.path.join(app.config['UPLOAD_FOLDER'], label_file))
    
    return render_template('player.html', filename=filename, has_labels=has_labels)

if __name__ == '__main__':
    app.run(debug=True, port=5000)

