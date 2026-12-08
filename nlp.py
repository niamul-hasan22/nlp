
# ============================================================
# NATURAL LANGUAGE PROCESSING LAB - COMPLETE PRACTICAL
# ============================================================
#
# INSTALLATION COMMAND (RUN IN TERMINAL):
#
# pip install nltk pandas numpy matplotlib gTTS g2p-en openai-whisper
#
# FOR GOOGLE COLAB, RUN:
#
# !pip install nltk pandas numpy matplotlib gTTS g2p-en openai-whisper
# !apt-get install -y ffmpeg
#
# DOWNLOAD NLTK DATA (INCLUDED BELOW):
#
# ============================================================


import nltk
import re
import random
from collections import Counter
from datetime import datetime

# Download NLTK datasets
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('cmudict', quiet=True)

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer


# ============================================================
# 1. TEXT TOKENIZATION AND STOP WORD REMOVAL
# ============================================================

print("\n========== 1. TOKENIZATION AND STOP WORD REMOVAL ==========")

text = "Natural Language Processing is an interesting subject."

# Tokenization
tokens = word_tokenize(text)

print("Original Text:", text)
print("Tokens:", tokens)

# Stop word removal
stop_words = set(stopwords.words('english'))

filtered_words = [
    word for word in tokens
    if word.lower() not in stop_words and word.isalpha()
]

print("After Stop Word Removal:", filtered_words)


# ============================================================
# 2. WORD ANALYSIS AND WORD GENERATION
# ============================================================

print("\n========== 2. WORD ANALYSIS AND GENERATION ==========")

word = "happy"

synonyms = set()
antonyms = set()

# Find synonyms and antonyms
for syn in wordnet.synsets(word):

    for lemma in syn.lemmas():

        synonyms.add(lemma.name())

        if lemma.antonyms():
            antonyms.add(lemma.antonyms()[0].name())

print("Original Word:", word)
print("Synonyms:", list(synonyms)[:10])
print("Antonyms:", list(antonyms)[:10])

# Generate a word from synonyms
if synonyms:
    generated_word = random.choice(list(synonyms))
    print("Generated Word:", generated_word)


# ============================================================
# 3. WORD SENSE DISAMBIGUATION (WSD)
# ============================================================

print("\n========== 3. WORD SENSE DISAMBIGUATION ==========")

from nltk.wsd import lesk

sentence = "I went to the bank to deposit money."
target_word = "bank"

tokens = word_tokenize(sentence)

# Find the correct meaning
meaning = lesk(tokens, target_word)

print("Sentence:", sentence)
print("Target Word:", target_word)

if meaning:
    print("Meaning:", meaning.definition())
else:
    print("Meaning not found")


# ============================================================
# 4. STEMMING USING NLTK
# ============================================================

print("\n========== 4. STEMMING ==========")

stemmer = PorterStemmer()

words = ["playing", "played", "plays", "running", "studies"]

for word in words:
    print(word, "->", stemmer.stem(word))


# ============================================================
# 5. POS TAGGING AND WORD POS IDENTIFICATION
# ============================================================

print("\n========== 5. POS TAGGING ==========")

sentence = "The student is reading a book."

tokens = word_tokenize(sentence)

# POS tagging
tags = nltk.pos_tag(tokens)

print("Sentence:", sentence)

for word, tag in tags:

    if tag.startswith("NN"):
        category = "Noun"

    elif tag.startswith("VB"):
        category = "Verb"

    elif tag.startswith("JJ"):
        category = "Adjective"

    elif tag.startswith("RB"):
        category = "Adverb"

    else:
        category = "Other"

    print(word, ":", tag, ":", category)


# ============================================================
# 6. MORPHOLOGICAL ANALYSIS, N-GRAM AND SMOOTHING
# ============================================================

print("\n========== 6. MORPHOLOGY AND N-GRAM ==========")

lemmatizer = WordNetLemmatizer()

words = ["playing", "studies", "cars", "running"]

# Morphological analysis using lemmatization
print("\nMorphological Analysis:")

for word in words:
    print(word, "->", lemmatizer.lemmatize(word))


# N-Gram Generation
print("\nN-Gram Generation:")

sentence = "I love natural language processing"

tokens = word_tokenize(sentence.lower())

# Unigram
print("Unigram:", list(nltk.unigrams(tokens)))

# Bigram
print("Bigram:", list(nltk.bigrams(tokens)))

# Trigram
print("Trigram:", list(nltk.trigrams(tokens)))


# N-Gram Laplace Smoothing
print("\nN-Gram Smoothing:")

train_text = "I love NLP I love Python I study NLP"

train_tokens = word_tokenize(train_text.lower())

unigrams = Counter(train_tokens)
bigrams = Counter(nltk.bigrams(train_tokens))

word1 = "i"
word2 = "love"

V = len(unigrams)

probability = (
    bigrams[(word1, word2)] + 1
) / (
    unigrams[word1] + V
)

print("Word Pair:", word1, word2)
print("Smoothed Probability:", probability)


# ============================================================
# 7. POS TAG AMBIGUITY RESOLUTION
# TRANSITION AND EMISSION PROBABILITIES
# ============================================================

print("\n========== 7. POS AMBIGUITY RESOLUTION ==========")

def resolve_ambiguity(prev_tag, target_word, probabilities):

    tags = ["NOUN", "VERB"]

    best_tag = None
    max_score = 0

    for tag in tags:

        transition = probabilities["transitions"][prev_tag][tag]

        emission = probabilities["emissions"][tag][target_word]

        score = transition * emission

        print(tag, "Score:", score)

        if score > max_score:
            max_score = score
            best_tag = tag

    return best_tag, max_score


probabilities = {

    "transitions": {
        "DET": {
            "NOUN": 0.75,
            "VERB": 0.07
        }
    },

    "emissions": {
        "NOUN": {
            "book": 0.015
        },

        "VERB": {
            "book": 0.003
        }
    }
}

# Example: Open the book.
result = resolve_ambiguity("DET", "book", probabilities)

print("Winning Tag:", result[0])
print("Maximum Score:", result[1])


# ============================================================
# 8. GRAPHEME-TO-PHONEME (G2P) CONVERSION
# ============================================================

print("\n========== 8. G2P CONVERSION ==========")

from g2p_en import G2p

g2p = G2p()

word = "hello"

phonemes = g2p(word)

print("Original Word:", word)
print("Phonemes:", phonemes)


# ============================================================
# 9. TEXT-TO-SPEECH (TTS)
# ============================================================

print("\n========== 9. TEXT TO SPEECH ==========")

from gtts import gTTS

text = "Hello, I am a student of Computer Science and Engineering."

# Convert text into speech
tts = gTTS(text=text, lang='en')

# Save audio
tts.save("speech.mp3")

print("Audio generated successfully!")
print("Saved as speech.mp3")


# ============================================================
# 10. AUTOMATIC SPEECH RECOGNITION (ASR)
# ============================================================

print("\n========== 10. AUTOMATIC SPEECH RECOGNITION ==========")

import whisper

# Load Whisper model
model = whisper.load_model("base")

# Use the audio generated in Program 9
audio_file = "speech.mp3"

# Convert audio into text
result = model.transcribe(audio_file)

print("Recognized Text:")
print(result["text"])


# ============================================================
# 11. DATA STANDARDIZATION AND VALIDATION
# EXAM QUESTION 1
# ============================================================

print("\n========== 11. DATA STANDARDIZATION ==========")

text = """Welcome to Jatiya Kabi Kazi Nazrul Islam University.
Our next international conference on computer science
will take place on 14-11-2027."""

# Remove extra spaces
standardized_text = re.sub(r'\s+', ' ', text).strip()

# Convert to lowercase
standardized_text = standardized_text.lower()

# Extract date
date = re.search(r'\d{2}-\d{2}-\d{4}', standardized_text)

print("Standardized Text:", standardized_text)

if date:

    date_value = date.group()

    try:
        valid_date = datetime.strptime(date_value, "%d-%m-%Y")
        print("Valid Date:", valid_date.strftime("%Y-%m-%d"))

    except ValueError:
        print("Invalid Date")


# ============================================================
# 12. POS TAGGING AND WORD IDENTIFICATION
# EXAM QUESTION 2
# ============================================================

print("\n========== 12. EXAM POS TAGGING ==========")

text = """Jatiya Kabi Kazi Nazrul Islam University
is a beautiful public university named after our national poet."""

tokens = word_tokenize(text)

tags = nltk.pos_tag(tokens)

for word, tag in tags:

    if tag.startswith("NN"):
        category = "Noun"

    elif tag.startswith("VB"):
        category = "Verb"

    elif tag.startswith("JJ"):
        category = "Adjective"

    elif tag.startswith("RB"):
        category = "Adverb"

    else:
        category = "Other"

    print(word, ":", tag, ":", category)


# ============================================================
# 13. TEXT CLEANING AND NORMALIZATION
# EXAM QUESTION 3
# ============================================================

print("\n========== 13. TEXT CLEANING AND NORMALIZATION ==========")

text = """Hello, this is Dr. Das. My phone number is
01721000123, and my date of birth is 19-11-1980."""

# Convert to lowercase
clean_text = text.lower()

# Remove extra spaces
clean_text = re.sub(r'\s+', ' ', clean_text).strip()

# Extract phone number
phone = re.search(r'\b\d{11}\b', clean_text)

# Extract date
date = re.search(r'\b\d{2}-\d{2}-\d{4}\b', clean_text)

# Remove unnecessary commas
clean_text = clean_text.replace(",", "")

print("Original Text:", text)
print("Cleaned Text:", clean_text)

if phone:
    print("Phone Number:", phone.group())

if date:
    print("Date of Birth:", date.group())


# ============================================================
# 14. AUTOMATIC SPEECH RECOGNITION
# EXAM QUESTION 4
# ============================================================

print("\n========== 14. EXAM ASR ==========")

from gtts import gTTS
import whisper

text = """I am a student of Computer Science and Engineering.
My session is 2021-22."""

# Generate audio
tts = gTTS(text=text, lang='en')
tts.save("student.mp3")

print("Audio Generated: student.mp3")

# Load Whisper
model = whisper.load_model("base")

# Recognize speech
result = model.transcribe("student.mp3")

print("Recognized Text:")
print(result["text"])


# ============================================================
# 15. POS AMBIGUITY RESOLUTION
# EXAM QUESTION: READ THIS BOOK
# ============================================================

print("\n========== 15. READ THIS BOOK ==========")

sentence = "Read this book."

result = resolve_ambiguity(
    "DET",
    "book",
    probabilities
)

print("Sentence:", sentence)
print("Predicted POS:", result[0])
print("Score:", result[1])


# ============================================================
# END OF COMPLETE NLP LAB PRACTICAL
# ============================================================

print("\n========== ALL PROGRAMS COMPLETED ==========")
