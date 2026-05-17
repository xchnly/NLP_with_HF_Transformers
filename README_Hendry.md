<h1 align="center"> Natural Language Processing with Hugging Face Transformers </h1>
<p align="center"> Generative AI Guided Project on Cognitive Class by IBM</p>

<div align="center">

<img src="https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54">
<img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white">

</div>

## Name : Hendry

## My Exercises : 

### 1. Exercise 1 - Sentiment Analysis

```python
# Task:
specific_model = pipeline(model="cardiffnlp/twitter-roberta-base-sentiment")
data = "Artificial intelligence and automation are already causing friction in the workforce. Should schools revamp existing programs for topics like #AI, or are new research areas required?"
specific_model(data)

# Alternative Model:
original_model = pipeline("sentiment-analysis")
data = "Artificial intelligence and automation are already causing friction in the workforce. Should schools revamp existing programs for topics like #AI, or are new research areas required?"
original_model(data)
```

Result (Twitter RoBERTa) : 

```
[{'label': 'LABEL_1', 'score': 0.5272253155708313}]
```

Result (Original DistilBERT) : 

```
[{'label': 'NEGATIVE', 'score': 0.9989722967147827}]
```

Analisis pada Exercise 1 :

Analisis sentimen ini menunjukkan pentingnya memilih model yang tepat untuk kasus penggunaan spesifik. Ketika menggunakan model Twitter RoBERTa yang dilatih pada data Twitter, model menunjukkan klasifikasi sentimen netral. Namun, ketika menggunakan model DistilBERT standar, model dengan benar mengidentifikasi teks sebagai memiliki sentimen NEGATIF dengan kepercayaan yang sangat tinggi (0.999). Ini menunjukkan bahwa nada kritis teks tentang gangguan tenaga kerja lebih baik dikenali oleh pengklasifikasi sentimen tujuan umum. Pilihan model secara signifikan mempengaruhi hasil, dan model khusus domain mungkin memerlukan interpretasi label yang berbeda.

---

### 2. Exercise 2 - Topic Classification

```python
# Task:
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
classifier(
    "I love travelling and learning new cultures",
    candidate_labels=["art", "education", "travel"],
)
```

Result : 

```
{
  'sequence': 'I love travelling and learning new cultures',
  'labels': ['travel', 'education', 'art'],
  'scores': [0.9902300238609314, 0.005778131075203419, 0.003991869743913412]
}
```

Analisis pada Exercise 2 :

Pengklasifikasi zero-shot berhasil mengidentifikasi "travel" sebagai topik dominan dengan kepercayaan yang luar biasa (0.990), diikuti oleh "education" dan "art" dengan skor yang jauh lebih rendah. Ini menunjukkan kemampuan model yang kuat dalam memahami makna semantik dan menghubungkan konten dengan kategori paling relevan tanpa fine-tuning khusus tugas. Penyebutan eksplisit "travelling" dalam teks dikombinasikan dengan konteks pembelajaran memungkinkan model untuk memprioritaskan travel sebagai topik utama sambil mengakui relevansi sekunder dengan pendidikan.

---

### 3. Exercise 3 - Text Generation

```python
# Task:
generator = pipeline('text-generation', model = 'gpt2')
generator(
    "The quick brown fox jumps over the lazy dog and",
    max_length=50,
    num_return_sequences=2
)
```

Result (Sequence 1) : 

```
The quick brown fox jumps over the lazy dog and picks up his toy and the two of them begin to play together.

The two of them both get extremely excited and start playing together. The two of them both get extremely excited and start playing together.

"I love you too." Blake said, not wanting to give her a bad taste.
```

Result (Sequence 2) : 

```
The quick brown fox jumps over the lazy dog and the red fox follows. The quick brown fox jumps over the lazy dog and the red fox follows. [repeats]
```

Analisis pada Exercise 3 :

Model pembangkit teks GPT-2 menghasilkan kelanjutan kreatif dan koheren dari prompt masukan. Urutan pertama memperluas narasi dengan adegan bermain yang menyenangkan antara rubah, menggabungkan dialog karakter dan ekspresi emosional. Urutan kedua membuat pola berulang yang, meskipun benar secara tata bahasa, menunjukkan kecenderungan model untuk mengulang saat memperluas teks. Ini mendemonstrasikan baik kekuatan model transformer dalam menghasilkan teks yang kontekstual sesuai maupun keterbatasan mereka dalam hal pengulangan saat menghasilkan urutan yang lebih panjang. Model berhasil mempertahankan alur narasi dan koherensi semantik di seluruh proses pembuatan.

---

### 4. Exercise 4 - Name Entity Recognition

```python
# Task:
nlp = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english")
example = "Her name is Anjela and she lives in Seoul."
ner_results = nlp(example)
```

Result : 

```
[
  {'entity': 'I-PER', 'score': 0.99849594, 'word': 'An'},
  {'entity': 'I-PER', 'score': 0.99858356, 'word': '##je'},
  {'entity': 'I-PER', 'score': 0.9989097, 'word': '##la'},
  {'entity': 'I-LOC', 'score': 0.9992236, 'word': 'Seoul'}
]
```

Analisis pada Exercise 4 :

Model Named Entity Recognition dengan akurat mengidentifikasi dan mengekstrak entitas dari teks masukan dengan skor kepercayaan tinggi. Nama orang "Anjela" diidentifikasi dengan benar meski terpecah menjadi unit subword (An, ##je, ##la), dengan skor kepercayaan yang konsisten di atas 0.998. Lokasi "Seoul" dengan benar diklasifikasikan sebagai entitas lokasi dengan kepercayaan 0.999. Ini menunjukkan kemampuan model yang kuat dalam mengenali entitas bahkan ketika mereka terpecah menjadi token subword, dan kinerjanya yang sangat baik dalam tugas ekstraksi informasi praktis. Skor kepercayaan yang tinggi menunjukkan keandalan model yang kuat untuk aplikasi dunia nyata.

---

### 5. Exercise 5 - Question Answering

```python
# Task:
question_answerer = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
question_answerer(
    question="What is the capital city of Canada?",
    context="Canada's capital city is Ottawa, located in the eastern portion of Southern Ontario. It lies on the south bank of the [...]"
)
```

Result : 

```
{'score': 0.9664448097446439, 'start': 25, 'end': 31, 'answer': 'Ottawa'}
```

Analisis pada Exercise 5 :

Model question-answering menunjukkan kinerja yang sangat baik dalam mengekstrak jawaban yang presisi dari konteks yang disediakan. Dengan skor kepercayaan 0.966, model dengan benar mengidentifikasi "Ottawa" sebagai jawaban atas pertanyaan tentang ibu kota Kanada. Model dengan akurat menemukan span jawaban dalam konteks dan mengekstrak kata yang tepat. Ini menunjukkan kemampuan model dalam memahami pertanyaan kompleks dan melakukan ekstraksi span teks berbutir halus, menjadikannya sangat berguna untuk penarikan informasi, sistem FAQ, dan aplikasi analisis dokumen otomatis.

---

### 6. Exercise 6 - Text Summarization

```python
# Task:
tokenizer = AutoTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")
model = AutoModelForSeq2SeqLM.from_pretrained("sshleifer/distilbart-cnn-12-6")

text_to_summarize = """
Indonesia adalah negara kepulauan terbesar di dunia, terletak di antara Samudra Hindia dan Samudra Pasifik. 
Dengan lebih dari 17,000 pulau, Indonesia memiliki keanekaragaman hayati dan budaya yang luar biasa. 
Ibu kota, Jakarta, adalah pusat ekonomi dan politik yang sibuk, sedangkan Bali dikenal sebagai destinasi wisata internasional terkemuka.
"""
```

Result : 

```
Indonesia memiliki keanekaragaman hayati dan budaya yang luar biasa. Ibu kota, Jakarta, adalah pusat ekonomi dan politik yang sibuk, sedangkan Bali dikenal sebagai destinasi.
```

Analisis pada Exercise 6 :

Model perangkuman teks dengan efektif menyingkat suatu bagian bahasa Indonesia yang lebih panjang menjadi ringkasan yang ringkas sambil mempertahankan informasi paling penting. Model berhasil mempertahankan poin kunci tentang keberagaman hayati Indonesia, keragaman budaya, Jakarta sebagai pusat ekonomi, dan Bali sebagai tujuan wisata. Dengan menghilangkan detail yang kurang kritis (seperti jumlah spesifik pulau dan koordinat geografis), model menunjukkan kemampuan perangkuman abstruktif yang kuat. Ringkasan keluaran koheren, benar secara tata bahasa, dan menangkap esensi teks asli, menjadikannya berharga untuk memproses volume teks besar dan membuat ikhtisar singkat.

---

### 7. Exercise 7 - Translation

```python
# Task:
tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-de")
model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-de")

english_sentence = "The weather is beautiful today."
```

Result : 

```
Das Wetter ist heute schön.
```

Analisis pada Exercise 7 :

Model penerjemah Inggris-ke-Jerman menghasilkan terjemahan yang akurat dan alami dari kalimat Inggris. Model dengan benar menerjemahkan "The weather" menjadi "Das Wetter," "beautiful" menjadi "schön," dan mempertahankan referensi temporal "today" dengan "heute." Terjemahan mempertahankan makna asli dan mempertahankan kebenaran tata bahasa dalam bahasa target. Model Helsinki-NLP OPUS-MT menunjukkan kinerja yang kuat untuk tugas penerjemahan tujuan umum, menjadikannya cocok untuk aplikasi multibahasa, komunikasi lintas bahasa, dan lokalisasi konten. Akurasi terjemahan menunjukkan kematangan model penerjemahan berbasis transformer.

---

## Analisis Proyek Keseluruhan

Proyek latihan komprehensif ini menampilkan keserbagunaan dan aplikasi praktis Hugging Face Transformers di seluruh tujuh tugas NLP fundamental. Setiap latihan menunjukkan:

- **Analisis Sentimen**: Memahami nada emosional dan klasifikasi yang bergantung pada konteks
- **Klasifikasi Topik**: Memetakan konten ke kategori yang telah ditentukan tanpa pelatihan khusus tugas
- **Pembangkit Teks**: Membuat kelanjutan yang koheren dan kontekstual sesuai
- **Pengenalan Entitas Bernama**: Mengekstrak dan mengklasifikasi entitas penting dengan presisi tinggi
- **Menjawab Pertanyaan**: Melakukan ekstraksi span dan pemahaman berbutir halus
- **Perangkuman Teks**: Menyingkat informasi sambil mempertahankan makna esensial
- **Penerjemahan**: Mengonversi teks di seluruh bahasa sambil mempertahankan kesetiaan semantik

Eksperimen menyoroti pentingnya pemilihan model untuk kasus penggunaan spesifik, keandalan model transformer terlatih sebelumnya, dan penerapabilitas mereka terhadap tantangan NLP dunia nyata. Hugging Face Transformers terbukti menjadi alat yang sangat diperlukan untuk tugas pemrosesan bahasa alami modern.
