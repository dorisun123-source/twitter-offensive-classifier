# Twitter Offensive Content Classifier

## 1. Cấu trúc thư mục

Đặt các tệp sau cùng một thư mục:

- app.py
- final_offensive_classifier.pkl
- tfidf_vectorizer.pkl
- requirements.txt

## 2. Cài đặt thư viện

Mở Terminal tại thư mục dự án và chạy:

```bash
python -m pip install -r requirements.txt
```

## 3. Chạy ứng dụng

```bash
streamlit run app.py
```

Ứng dụng sẽ mở trong trình duyệt tại địa chỉ local do Streamlit cung cấp.

Lưu ý: Hai tệp pickle phải được tạo tương thích với phiên bản scikit-learn dùng để lưu mô hình.
Không huấn luyện lại mô hình hoặc fit lại TF-IDF trong ứng dụng.
