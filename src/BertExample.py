import tensorflow as tf
import tensorflow_hub as hub #type:ignore


# URLs válidas en tfhub.dev
preprocess_url = "https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3"
encoder_url = "https://tfhub.dev/tensorflow/bert_en_uncased_L-12_H-768_A-12/3"

bert_preprocess_model = hub.KerasLayer(preprocess_url)

text_test = ['nice movie indeed', 'I love pyhton programming']
text_preprocessed = bert_preprocess_model(text_test)
text_preprocessed.keys()

bert_model = hub.KerasLayer(encoder_url)

bert_results = bert_model(text_preprocessed)
bert_results.keys()

bert_results['pooled_output']

bert_results['encoder_outputs'][-1]==bert_results['sequence_output']
