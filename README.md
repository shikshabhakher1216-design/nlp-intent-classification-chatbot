# nlp-intent-classification-chatbot
"A Deep Learning-based Intent Classification Chatbot comparing SimpleRNN, LSTM, and GRU architectures built with TensorFlow/Keras, Pandas, and Scikit-Learn."


# 🤖 Intent Classification Chatbot (RNN vs. LSTM vs. GRU)

An end-to-end Natural Language Processing (NLP) intent classification engine and interactive chatbot pipeline built with **TensorFlow / Keras**, **Pandas**, and **Scikit-Learn**.

This project trains and compares three distinct Recurrent Neural Network architectures (**SimpleRNN**, **LSTM**, and **GRU**) across **9 intent categories**.

---

## 📌 Project Overview & Intent Categories

The dataset consists of user query samples classified across 9 intent classes:
1. `greeting`
2. `product`
3. `return_policy`
4. `order_status`
5. `shipping`
6. `payment`
7. `support`
8. `thanks`
9. `goodbye`

---

## ⚙️ NLP & Model Pipeline

1. **Preprocessing & Tokenization:** Uses Keras `Tokenizer` (vocabulary limit of 10,000 words) and `pad_sequences` (max sequence length = 10).
2. **Label Encoding:** `LabelEncoder` maps string intents to numerical target vectors (`sparse_categorical_crossentropy`).
3. **Architectural Comparison:**
   * **SimpleRNN:** Baseline recurrent model with Embedding (dim=32) + SimpleRNN(32) + Dense layers.
   * **LSTM (Long Short-Term Memory):** Captures long-range context dependencies via memory cell gates.
   * **GRU (Gated Recurrent Unit):** Streamlined recurrent architecture with update/reset gates for efficient training.
4. **Interactive Chatbot Inference:** Predicts intent in real-time and maps the target class back to standard responses via `inverse_transform`.

---

## 📊 Model Comparison Setup

```text
+-------+--------------------+
| Model | Training Epochs    |
+-------+--------------------+
| RNN   | 100 (batch_size=8) |
| LSTM  | 100                |
| GRU   | 100                |
+-------+--------------------+
🧰 Tech Stack
Language: Python

Deep Learning Framework: TensorFlow / Keras

Data Manipulation & Preprocessing: Pandas, NumPy, Scikit-Learn

Development Environment: Jupyter Notebook / Google Colab
