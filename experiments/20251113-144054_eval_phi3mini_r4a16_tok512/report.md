# Eval Report — 20251113-144054
- Adapter: `C:/Users/Gazal/Documents/Self_Studies/Summarization SFT/models/adapters/phi3mini_r4a16_tok512_run1`
## Aggregate (concise SYSTEM)
- Base avg sentences: 2.55 | LoRA: 2.90
- Base avg tokens   : 48.45  | LoRA: 52.65
- Base avg chars    : 233.5 | LoRA: 248.8
## Aggregate (neutral SYSTEM)
- Base avg sentences: 2.40 | LoRA: 2.40
- Base avg tokens   : 50.35  | LoRA: 48.35
- Base avg chars    : 246.2 | LoRA: 231.6

## First 5 Examples

**SYSTEM=concise**  
**Q:** Explain transformers in NLP in simple words.
- **Base:** Transformers are a deep learning model that is used for NLP tasks like text classification, text generation, and translation. They are based on a mechanism called attention that allows them to focus on specific parts of a text while processing it. This is useful for tasks like translation, where the model needs to understand the context  
- **LoRA:** Transformers are neural network models that are used for processing text data. The model can understand the context of the text by looking at the words and sentences around it. This allows the model to better understand the meaning of the text.

**SYSTEM=concise**  
**Q:** Compare supervised and unsupervised learning.
- **Base:** Supervised learning is a machine learning technique where a model learns from labeled data to predict a label for unlabeled data. Supervised learning models are trained with a set of data that includes both inputs and outputs, and the model learns to map the inputs to the outputs. The model is then evaluated on  
- **LoRA:** Supervised learning is a type of machine learning where a model is trained on a labeled dataset. The model learns to make predictions based on the features of the data and the labels. Unsupervised learning is a type of machine learning where a model is trained on an unlabeled dataset. The model learns

**SYSTEM=concise**  
**Q:** Summarize the causes of World War I.
- **Base:** World War I, also known as the Great War, was caused by a complex web of factors, including: nationalism, imperialism, militarism, the alliance system, and the assassination of Archduke Franz Ferdinand.  
- **LoRA:** World War I was the result of a complex set of interlocking factors. Some of the major causes were: 1. Militarism: the build-up of armaments and military capabilities of nations. 2. Imperialism: the competition among nations for colonies and trade markets.

**SYSTEM=concise**  
**Q:** Why do airplanes create lift?
- **Base:** Airplanes create lift because the air pressure under the wings is lower than the air pressure on top of the wings. This difference in pressure is due to the shape of the wings.  
- **LoRA:** Airplanes create lift due to Bernoulli's Principle. Lift is created due to the difference in air pressure above and below the wing. As air flows faster over the top of the wing, the pressure above the wing decreases.

**SYSTEM=concise**  
**Q:** What is overfitting and how to prevent it?
- **Base:** Overfitting is a modeling error which occurs when a statistical model is based on a small amount of data. A model is said to be overfit when it is based on a small amount of data and performs well on that data but fails to predict new data. To prevent overfitting, the model should be  
- **LoRA:** Overfitting is when a model performs well on the training data but poorly on the test data. This can happen when the model is too complex and tries to fit the noise in the training data instead of the true underlying patterns. Overfitting can be prevented by using techniques such as cross-validation, regular