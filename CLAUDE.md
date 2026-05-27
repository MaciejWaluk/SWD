# CLAUDE.md — Projekt SWD (Systemy Wspomagania Decyzji)

## Opis projektu

Modułowa aplikacja webowa wspomagania decyzji, budowana przyrostowo w kolejnych iteracjach zajęć. Stack: **Python + Streamlit + Plotly + Pandas**.

Uruchomienie:
```bash
pip install streamlit pandas numpy plotly openpyxl
streamlit run app.py
```

Aplikacja działa na `http://localhost:8501`.

---

## Status modułów

### Moduł 1 — Operacje na danych (`app.py`) ✅ ZAIMPLEMENTOWANY

Zaimplementowany przez członka zespołu. Pokrywa **cały zakres** wymagań modułu 1:

| Funkcjonalność | Status | Lokalizacja w kodzie |
|---|---|---|
| Wczytywanie pliku tekstowego (spacja/tab/średnik, auto-detekcja) | ✅ | `detect_separator()`, `parse_text_data()` |
| Ignorowanie linii `#` (komentarze) | ✅ | `parse_text_data()` |
| Opcjonalny wiersz nagłówkowy | ✅ | checkbox `has_header` |
| Dane tekstowe i numeryczne (auto-konwersja) | ✅ | `parse_text_data()` → `pd.to_numeric` |
| Wczytywanie Excel (.xlsx/.xls) | ✅ (dla chętnych) | tab "Excel (.xlsx)" |
| Wklejanie danych z Excela | ✅ (dla chętnych) | tab "Wklej z Excela" |
| Zamiana tekstu na liczby (alfabet / kolejność wystąpienia) | ✅ | `text_to_numeric()` |
| Dyskretyzacja na n równych przedziałów | ✅ | `discretize()` |
| Standaryzacja Z-score (ręcznie, bez sklearn) | ✅ | `standardize()` |
| Zmiana zakresu `<min,max>` → `<a,b>` | ✅ | `rescale()` |
| Podświetlanie p% najmniejszych/największych wartości | ✅ | `highlight_outliers()` |
| Wykres 2D (scatter) z kolorami/znacznikami klas | ✅ | strona "Wykresy" → tab "Wykres 2D" |
| Wykres 3D (scatter) z kolorami klas | ✅ | strona "Wykresy" → tab "Wykres 3D" |

---

### Moduł 2 — Klasyfikacja ✅ ZAIMPLEMENTOWANY

| Funkcjonalność | Status | Lokalizacja w kodzie |
|---|---|---|
| Kolumna decyzyjna (dowolna) + wybór trybu | ✅ | top of PAGE 4 |
| k-NN (k, metryka: euklidesowa/manhattan) | ✅ | `knn_predict()`, `knn_loo()` |
| Gaussian Naive Bayes (epsilon) | ✅ | `nb_fit()`, `nb_predict()`, `nb_loo()` |
| Drzewo decyzyjne CART/ID3 (max_depth, min_samples_split) | ✅ | `TreeNode`, `dt_build()`, `dt_predict_single()`, `dt_loo()` |
| Random Forest (n_trees, max_depth, min_samples_split) | ✅ | `rf_fit()`, `rf_predict_single()`, `rf_loo()` |
| Regresja logistyczna OvR (η, iters, tol) | ✅ | `lr_fit_ovr()`, `lr_predict_single()`, `lr_loo()` |
| Tryb klasyfikacji: wyniki per metoda + głosowanie majority vote | ✅ | `clf_majority_vote()`, TAB Wyniki |
| Tryb oceny jakości: Leave-One-Out | ✅ | `*_loo()` + st.spinner |
| Dokumentacja inline (sekcja 2.5) | ✅ | PAGE 6 Dokumentacja |

**Implementacja:** wszystkie algorytmy ręcznie, bez sklearn. `math` z stdlib (log2, exp, pi).

---

### Moduł 3 — Klasyfikator własny (implementacja) ✅ ZAIMPLEMENTOWANY

| Funkcjonalność | Status | Lokalizacja w kodzie |
|---|---|---|
| Algorytm hiperpłaszczyzn osio-równoległych (scoring: czystość + liczebność) | ✅ | `axp_best_split()`, `axp_fit()` |
| Przypisanie wektorów binarnych do punktów | ✅ | `axp_fit()` — bit 1 dla odciętych, 0 dla pozostałych |
| Nowy zbiór danych (b1…bk + klasa) | ✅ | TAB Wyniki → "Nowy zbiór danych" |
| Pobieranie nowego zbioru (.txt, tab-sep) | ✅ | `st.download_button` |
| Weryfikacja separowalności liniowej | ✅ | `axp_check_separability()` |
| Wizualizacja 2D (scatter + linie podziału) | ✅ | Plotly `add_shape` (gdy 2 atrybuty numeryczne) |
| Dokumentacja inline (sekcja 2.6) | ✅ | PAGE 6 Dokumentacja |

**Scoring:** `(czystość strony, liczba dominującej klasy)` — preferuje czyste strony jednoklasowe przed stroną mieszaną o tej samej liczebności. Dzięki temu algorytm wybiera np. czystą grupę 5B zamiast mieszanej 4A+5B.
**Bit assignment:** na każdym kroku WSZYSTKIE n punktów dostają bit — odcięte=1, reszta (w tym już przetworzone)=0 → wektory tej samej długości k.
**Punkt ostatni:** gdy 1 punkt pozostaje w active i nie ma możliwego podziału (1 unikalna wartość), axp_best_split zwraca None i pętla się kończy — punkt dostaje same zera.
**Separowalność:** `axp_check_separability` sprawdza czy każdy unikalny tuple(code) → dokładnie 1 klasa.

---

## Architektura `app.py`

```
app.py
├── Konfiguracja strony + CSS (dark theme, fonty JetBrains Mono + Syne)
├── Stałe: CLASS_COLORS[10], CLASS_SYMBOLS[10]
├── Session state (Moduł 1): df_original, df, df_display, header, text_mappings
├── Session state (Moduł 2): clf_results, clf_loo_results, clf_ran, clf_mode_last
├── Session state (Moduł 3): axp_ran, axp_hyperplanes, axp_codes, axp_X, axp_y
├── Helpery — Moduł 1 (czyste funkcje, df.copy() na wejściu):
│   ├── detect_separator(text) → str
│   ├── parse_text_data(text, has_header) → DataFrame
│   ├── text_to_numeric(df, col, method) → (DataFrame, dict)
│   ├── discretize(df, col, n_bins) → DataFrame
│   ├── standardize(df, col) → DataFrame
│   ├── rescale(df, col, a, b) → DataFrame
│   └── highlight_outliers(df, col, pct) → (set, set)
├── Helpery — Moduł 2 (klasyfikatory ręczne, bez sklearn):
│   ├── clf_prepare(df, target_col) → (X: DataFrame numeryczny, y: Series)
│   ├── clf_majority_vote(results) → (winner, {class: [names]})
│   ├── _euclidean(a, b) / _manhattan(a, b) → float
│   ├── knn_predict / knn_loo
│   ├── nb_fit / nb_predict / nb_loo         ← Gaussian NB, log-likelihood
│   ├── TreeNode + _dt_entropy / _dt_best_split / dt_build / dt_predict_single / dt_loo
│   ├── rf_fit / rf_predict_single / rf_loo  ← bootstrap np.random.seed(i) per tree
│   └── _lr_sigmoid / _lr_fit_binary / lr_fit_ovr / lr_predict_single / lr_loo
├── Helpery — Moduł 3 (hiperpłaszczyzny):
│   ├── axp_prepare(df, target_col) → (X: DataFrame numeryczny, y: Series)
│   ├── axp_best_split(X, y, active_indices) → dict | None   ← scoring: (czystość, count)
│   ├── axp_fit(X, y, max_iters) → (hyperplanes, codes, remaining, hit_limit)
│   └── axp_check_separability(codes, y) → (bool, n_conflicts, mapping)
└── Strony (sidebar radio):
    ├── PAGE 1 "📂 Wczytaj dane"      — 3 taby: plik txt, Excel, wklej
    ├── PAGE 2 "🔢 Transformacje"     — 5 tabów
    ├── PAGE 3 "📊 Wykresy"           — 2 taby: 2D scatter, 3D scatter
    ├── PAGE 4 "🤖 Klasyfikacja"      — 3 taby: Parametry, Uruchom, Wyniki
    ├── PAGE 5 "🔬 Klasyfikator własny" — 3 taby: Parametry, Uruchom, Wyniki (+ scatter 2D)
    └── PAGE 6 "📋 Dokumentacja"      — inline docs (sekcje 2.1–2.6 + 3–5)
```

**Wzorce do zachowania przy rozbudowie:**
- Helpery zawsze zwracają `df.copy()` — nie mutują oryginału
- Stan globalny wyłącznie przez `st.session_state`
- Nowe strony dodawane jako kolejne wpisy w `page` radio + `elif page == ...` blok (dokumentacja zawsze ostatnia)
- Kolory klas: indeksowanie cykliczne `i % len(CLASS_COLORS)` — obsługuje >10 klas
- `clf_prepare` i `axp_prepare` filtrują do kolumn numerycznych (`select_dtypes(include=[np.number])`) — bezpieczne przy kolumnach tekstowych
- Wizualizacja 2D w Module 3: wyświetlana tylko gdy `X.shape[1] == 2`; linie podziału przez `fig.add_shape(type="line")` (nie `add_vline`/`add_hline` — brak w starszych wersjach Plotly)

---

## Konwencje kodu

- Język UI: **polski** (etykiety, komunikaty, dokumentacja inline)
- **Brak sklearn** — wszystkie algorytmy (transformacje i klasyfikatory) zaimplementowane ręcznie; dozwolone: `math` (stdlib), `numpy`, `pandas`
- Wykresy: **Plotly** (`plotly.graph_objects`) z dark theme (`#0f1117` / `#1a1d26`)
- Klasyfikatory używają `math.log2`, `math.exp`, `math.pi` zamiast odpowiedników numpy

---

## Zależności

| Pakiet | Wersja minimalna |
|--------|-----------------|
| Python | ≥ 3.10 |
| streamlit | ≥ 1.30 |
| pandas | ≥ 2.0 |
| numpy | ≥ 1.24 |
| plotly | ≥ 5.18 |
| openpyxl | ≥ 3.1 |

---

## Terminy

- Moduł 1 (Operacje na danych): ✅ zaimplementowany
- Moduł 2 (Klasyfikacja): ✅ zaimplementowany
- Moduł 3 (Klasyfikator - implementacja): ✅ zaimplementowany
