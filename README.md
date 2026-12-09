# Aplikace neuronových sítí 2026


## Přednášky

| #   | datum      | přednáška                                          | obsah                                              |
|-----|------------|----------------------------------------------------|----------------------------------------------------|
| 0.  | 23.9.2026  | [Úvod](slides/ans-00-intro.pdf)                    | podmínky předmětu, úvod                            |
| 1.  | 23.9.2026  | [Lineární klasifikace](slides/ans-01-linear.pdf)   | lineární klasifikace, softmax, svm                 |
| 2.  | 30.9.2026  | [Optimalizace](slides/ans-02-optimization.pdf)     | optimalizace, gradient, SGD, momentum, Adam        |
| 3.  | 7.10.2026  | [Zpětná propagace](slides/ans-03-backprop.pdf)     | zpětná propagace, reverzní aut. derivování         |
| 4.  | 14.10.2026 | [Trénování sítí v praxi I](slides/ans-04-mlp.pdf)  | vícevrstvý perceptron, aktivace, inicializace      |
| 5.  | 21.10.2026 | [Trénování sítí v praxi II](slides/ans-04-mlp.pdf) | regularizace, preprocessing, trénování             |
| 6.  | 4.11.2026  | [Konvoluční sítě](slides/ans-05-convolution.pdf)   | konvoluce, pooling, arch., transfer learning       |
| 7.  | 18.11.2026 | [Analýza konv. sítí](slides/ans-06-analysis.pdf)   | vizualizace, adversarialy, style transfer          |
| 8.  | 25.11.2026 | [Rekurentní sítě](slides/ans-07-recurrence.pdf)    | jaz. model, RNN, BPTT, LSTM, GRU, CTC              |
| 9.  | 2.12.2026  | [Attention](slides/ans-08-attention.pdf)           | attention, self att., transformer, GPT, BERT       |
| 10. | 9.12.2026  | [Generativní modely](slides/ans-09-generative.pdf) | autoenkodér, VAE, GAN, pix2pix, CycleGAN, StyleGAN |


## Úlohy

- Bodování úloh a termíny odevzdání jsou specifikovány v konfiguračním souboru [assignments.yaml](assignments.yaml).
- Odevzdání úlohy po termínu bude penalizováno odečtením 50 % bodů.
- Další podmínky a známkování jsou v přednášce [Úvod](slides/ans-00-intro.pdf).

| #  | úloha                                                           | body    | deadline   |
|----|-----------------------------------------------------------------|---------|------------|
| 1. | [Lineární klasifikace](assignments/linear_classification.ipynb) | 20 (32) | 20.10.2026 |
| 2. | [Dvouvrstvý perceptron](assignments/two_layer_perceptron.ipynb) | 14 (17) | 3.11.2026  |
| 3. | [Autograd](assignments/autograd.ipynb)                          | 33 (33) | 10.11.2026 |
| 4. | [Perceptron autogradem](assignments/perceptron_autograd.ipynb)  | 27 (41) | 24.11.2026 |
| 5. | [Neural knihovna](assignments/neural_library.ipynb)             | 18 (54) | 1.12.2026  |
| 6. | [Konvoluční síť](assignments/convolution.ipynb)                 | 22 (40) | 15.12.2026 |
| 7. | [Adversarial examples](assignments/adversarial_examples.ipynb)  | 0 (15)  | 5.1.2027   |
| 8. | [Znakový jazykový model](assignments/rnn.ipynb)                 | 23 (40) | 5.1.2027   |


## Nastavení

### 1. Balíčkovací manažer
- Předmět využívá [uv](https://docs.astral.sh/uv/) jako manažer balíčků.
- Lze jej nainstalovat příkazy  
  ```
  # Windows:
  winget install --id=astral-sh.uv  -e
  # Ubuntu:
  sudo snap install astral-uv
  # macOS brew:
  brew install uv
  # Other Linux distros and macOS:
  wget -qO- https://astral.sh/uv/install.sh | sh
  ```

### 2. Virtuální prostředí a instalace potřebných balíků
- Potřebné balíčky jsou uvedeny v souborech `pyproject.toml` a `uv.lock`.
- Pokud jsou uvedené soubory v aktuálním adresáři, všechny balíčky lze nainstalovat pomocí příkazu  
  ```
  uv sync
  ```
- Příkaz vytvoří sub-adresář `./.venv` a v něm nové virtuální prostředí se vším potřebným.

### 3. Obsah předmětu
- Úlohy jsou ve formě [Jupyter notebooks](https://jupyter.org/).
- Doporučený nástroj na práci s kódy je [Visual Studio Code](https://code.visualstudio.com/) s rozšířeními [Python](https://marketplace.visualstudio.com/items?itemName=ms-python.python) a [Jupyter](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter).
