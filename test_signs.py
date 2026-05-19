import sys, os
sys.path.insert(0, r'd:\New\ST_GCN_LSTM')
os.chdir(r'd:\New\ST_GCN_LSTM')
import sentence_signs as ss

tests = [
    'thank you',
    'good bye',
    'hello what are you',
    'yes please goodbye',
    'hello you are perfect',
]
for sentence in tests:
    print(f'\nSentence: {sentence}')
    for entry in ss.get_sign_images(sentence):
        status = 'IMAGE' if entry['found'] else 'NO-IMG'
        print(f'  [{status}]  {entry["word"]}  ->  {entry["filename"]}')
