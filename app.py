from flask import Flask, render_template, request, jsonify
import pandas as pd
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import os

app = Flask(__name__)

# --- 1. INISIALISASI NLP & MODEL GLOBAL ---
print("⚙️ Inisialisasi Sistem NLP dan Model Naive Bayes...")
factory = StemmerFactory()
stemmer = factory.create_stemmer()
vectorizer = TfidfVectorizer(max_features=1000)
model_nb = MultinomialNB()

eval_metrics = {}
cm_data = []
reviews_data = [] 

# --- 2. FUNGSI PEMBERSIH SAMPAH GOOGLE MAPS ---
def clean_google_garbage(text):
    if not isinstance(text, str): return ""
    if "Tanggapan dari pemilik" in text:
        text = text.split("Tanggapan dari pemilik")[0]
    if "Diterjemahkan oleh Google" in text:
        text = text.split("Diterjemahkan oleh Google")[0]
    text = re.sub(r'\d/5', '', text)
    sampah_google = ["BARU", "Lainnya", "Suka", "Bagikan", "Google", "", "", "", "ulasan", "foto", "Local Guide"]
    for kata in sampah_google:
        text = text.replace(kata, "")
    return text.strip()

# --- 3. FUNGSI MENGAMBIL NAMA PENGUNJUNG ---
def extract_name(text):
    if not isinstance(text, str): return "Anonim"
    match = re.search(r'^(.*?)\d/5', text)
    if match:
        name = match.group(1).replace("Local Guide", "").strip()
        return name if name else "Anonim"
    return "Anonim"

# --- 4. FUNGSI PREPROCESSING TEKS SASTRAWI ---
def preprocess_text(text):
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text) 
    stopwords = ['yang', 'dan', 'di', 'dari', 'untuk', 'ini', 'itu', 'dengan', 'adalah', 'ke', 'pada', 'saya']
    words = text.split()
    words = [w for w in words if w not in stopwords]
    stemmed_words = [stemmer.stem(w) for w in words]
    return " ".join(stemmed_words)

# --- 5. LOGIKA PELABELAN OTOMATIS ---
def auto_label(text):
    pos_words = ['bersih', 'nyaman', 'bagus', 'enak', 'ramah', 'luas', 'strategis', 'terbaik', 'puas', 'lengkap', 'keren', 'hebat', 'indah', 'mantap']
    neg_words = ['kotor', 'rusak', 'lama', 'buruk', 'mahal', 'kecewa', 'lambat', 'jelek', 'bau', 'bising', 'kurang', 'tidak', 'sempit', 'payah', 'parah', 'jorok', 'kasar']
    neu_words = ['biasa', 'lumayan', 'standar', 'cukup', 'oke']
    
    text_lower = str(text).lower()
    p_score = sum(1 for w in pos_words if w in text_lower)
    n_score = sum(1 for w in neg_words if w in text_lower)
    neu_score = sum(1 for w in neu_words if w in text_lower)
    
    if neu_score > p_score and neu_score > n_score: return 'Netral'
    if p_score == 0 and n_score == 0: return 'Netral'
    if p_score > n_score: return 'Positif'
    elif n_score > p_score: return 'Negatif'
    else: return 'Netral'

# --- 6. MEMUAT, MEMBERSIHKAN, DAN MELATIH MODEL ---
def load_and_train_model():
    global eval_metrics, cm_data, reviews_data
    file_path = 'data/ulasan_hermes_raw.csv'
    if not os.path.exists(file_path): 
        print("❌ File dataset tidak ditemukan!")
        return False
        
    print("⏳ Membaca Dataset...")
    df = pd.read_csv(file_path).dropna(subset=['Ulasan'])
    
    print("🧹 Membersihkan metadata...")
    df['Nama'] = df['Ulasan'].apply(extract_name)
    df['Ulasan_Murni'] = df['Ulasan'].apply(clean_google_garbage)
    df['Hanya_Bintang'] = df['Ulasan_Murni'].apply(lambda x: len(str(x)) <= 15)
    
    print("🏷️ Melakukan Pelabelan...")
    df['Label'] = df.apply(lambda row: 'Tanpa Teks' if row['Hanya_Bintang'] else auto_label(row['Ulasan_Murni']), axis=1)
    
    reviews_data = df[['Nama', 'Ulasan_Murni', 'Label', 'Hanya_Bintang']].head(300).to_dict('records')
    df_train_ready = df[~df['Hanya_Bintang']].copy()
    
    print("⏳ Melakukan Preprocessing TF-IDF...")
    df_train_ready['Teks_Bersih'] = df_train_ready['Ulasan_Murni'].apply(preprocess_text)
    df_train_ready = df_train_ready[df_train_ready['Teks_Bersih'].str.strip() != '']
    
    if len(df_train_ready) == 0: return False

    df_train, df_test = train_test_split(df_train_ready, test_size=0.2, random_state=42)
    X_train = vectorizer.fit_transform(df_train['Teks_Bersih'])
    y_train = df_train['Label']
    X_test = vectorizer.transform(df_test['Teks_Bersih'])
    y_test = df_test['Label']
    
    model_nb.fit(X_train, y_train)
    y_pred = model_nb.predict(X_test)
    
    eval_metrics['accuracy'] = round(accuracy_score(y_test, y_pred) * 100, 1)
    eval_metrics['precision'] = round(precision_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 1)
    eval_metrics['recall'] = round(recall_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 1)
    eval_metrics['f1'] = round(f1_score(y_test, y_pred, average='weighted', zero_division=0) * 100, 1)
    
    cm = confusion_matrix(y_test, y_pred, labels=['Negatif', 'Netral', 'Positif'])
    cm_data = cm.tolist()
    
    label_counts = df_train_ready['Label'].value_counts()
    eval_metrics['dist_pos'] = int(label_counts.get('Positif', 0))
    eval_metrics['dist_neu'] = int(label_counts.get('Netral', 0))
    eval_metrics['dist_neg'] = int(label_counts.get('Negatif', 0))
    eval_metrics['total_test'] = len(y_test)
    eval_metrics['total_bintang'] = len(df[df['Hanya_Bintang']])
    eval_metrics['total_data'] = len(df)
    
    print("✅ Model berhasil dilatih secara natural!")
    return True

load_and_train_model()

# --- 7. ROUTING WEB FLASK ---
@app.route('/')
def dashboard():
    return render_template('dashboard.html', metrics=eval_metrics, cm=cm_data, active_page='dashboard')

@app.route('/klasifikasi')
def klasifikasi():
    contoh_teks = {
        'positif': "Kamarnya sangat bersih, luas dan pelayanan staf ramah banget. Puas menginap di sini!",
        'netral': "Fasilitas hotelnya biasa saja, harganya standar dan lumayan untuk sekadar transit.",
        'negatif': "Kecewa sekali, AC kamarnya rusak dan pelayanannya lambat, kamarnya agak kotor."
    }
    return render_template('klasifikasi.html', metrics=eval_metrics, contoh=contoh_teks, active_page='klasifikasi')

@app.route('/data')
def data_ulasan():
    # DITAMBAHKAN metrics=eval_metrics agar base.html tidak error
    return render_template('data.html', reviews=reviews_data, metrics=eval_metrics, active_page='data')

@app.route('/grafik')
def grafik():
    return render_template('grafik.html', metrics=eval_metrics, active_page='grafik')

@app.route('/carakerja')
def carakerja():
    # DITAMBAHKAN metrics=eval_metrics agar base.html tidak error
    return render_template('carakerja.html', metrics=eval_metrics, active_page='carakerja')

@app.route('/kesimpulan')
def kesimpulan():
    return render_template('kesimpulan.html', metrics=eval_metrics, active_page='kesimpulan')

@app.route('/predict_api', methods=['POST'])
def predict_api():
    data = request.json
    ulasan_baru = data.get('text', '')
    if not ulasan_baru: return jsonify({'error': 'Teks kosong'})
    
    lower_text = ulasan_baru.lower()
    clean_punct = re.sub(r'[^a-z\s]', '', lower_text)
    words = clean_punct.split()
    stopwords = ['yang', 'dan', 'di', 'dari', 'untuk', 'ini', 'itu', 'dengan', 'adalah']
    no_stop = [w for w in words if w not in stopwords]
    
    final_stem = preprocess_text(ulasan_baru)
    if final_stem == "":
        return jsonify({
            'status': 'success',
            'sentiment': 'NETRAL',
            'log_case': clean_punct,
            'log_stop': str(no_stop),
            'log_stem': "Teks terlalu pendek"
        })

    vec_input = vectorizer.transform([final_stem])
    prediksi = model_nb.predict(vec_input)[0]
    
    return jsonify({
        'status': 'success',
        'sentiment': prediksi.upper(),
        'log_case': clean_punct,
        'log_stop': str(no_stop),
        'log_stem': final_stem
    })

if __name__ == '__main__':
    app.run(debug=True)