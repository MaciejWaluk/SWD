# DataLab — Systemy Wspomagania Decyzji

Modułowa aplikacja webowa wspomagania decyzji zbudowana w Pythonie z użyciem Streamlit, Plotly i Pandas. Wszystkie algorytmy zaimplementowane ręcznie — bez sklearn.

## Uruchomienie

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikacja działa na `http://localhost:8501`.

## Moduły

### 1. Wczytywanie danych
- Pliki tekstowe (`.txt`, `.csv`, `.tsv`, `.dat`) z auto-detekcją separatora (spacja / tab / średnik)
- Ignorowanie linii komentarzy (`#`)
- Opcjonalny wiersz nagłówkowy
- Wczytywanie z Excela (`.xlsx`) lub wklejanie danych ze schowka

### 2. Transformacje
- Zamiana tekstu na liczby (kolejność alfabetyczna lub kolejność wystąpień)
- Dyskretyzacja na n równych przedziałów
- Standaryzacja Z-score
- Zmiana zakresu `<min,max>` → `<a,b>`
- Podświetlanie p% najmniejszych / największych wartości

### 3. Wykresy
- Wykres 2D (scatter) z kolorami i znacznikami klas
- Wykres 3D (scatter) z kolorami klas

### 4. Klasyfikacja
Pięć klasyfikatorów z możliwością wyboru kolumny decyzyjnej:

| Metoda | Parametry |
|--------|-----------|
| k-NN | k, metryka (euklidesowa / Manhattan) |
| Naive Bayes (Gaussian) | epsilon (wygładzanie wariancji) |
| Drzewo decyzyjne (CART/ID3) | max_depth, min_samples_split |
| Random Forest | n_trees, max_depth, min_samples_split |
| Regresja logistyczna (OvR) | learning rate, iteracje, tolerancja |

Dwa tryby pracy:
- **Klasyfikacja nowego obiektu** — wpisz wartości atrybutów, każdy klasyfikator podaje klasę + głosowanie majority vote
- **Ocena jakości (LOO)** — Leave-One-Out cross-validation, wynik dokładności dla każdej metody

### 5. Klasyfikator własny — hiperpłaszczyzny osio-równoległe
- Iteracyjne wyznaczanie hiperpłaszczyzn równoległych do osi (scoring: czystość + liczebność)
- Przypisanie wektorów binarnych do punktów
- Eksport nowego zbioru danych (wektory + klasa) do pliku `.txt`
- Weryfikacja separowalności liniowej
- Wizualizacja 2D (scatter + linie podziału) dla zbiorów 2-atrybutowych

### 6. Dokumentacja
Dokumentacja inline wszystkich algorytmów i metod bezpośrednio w aplikacji.

## Struktura projektu

```
app.py                  # punkt wejścia, routing stron
constants.py            # kolory i symbole klas
requirements.txt
helpers/
    data.py             # transformacje danych
    classifiers.py      # k-NN, NB, DT, RF, LR
    hyperplanes.py      # klasyfikator własny (moduł 3)
views/
    page_load.py
    page_transforms.py
    page_charts.py
    page_clf.py
    page_axp.py
    page_docs.py
```

## Zależności

| Pakiet | Wersja minimalna |
|--------|-----------------|
| Python | ≥ 3.10 |
| streamlit | ≥ 1.30 |
| pandas | ≥ 2.0 |
| numpy | ≥ 1.24 |
| plotly | ≥ 5.18 |
| openpyxl | ≥ 3.1 |
