import streamlit as st


def render():
    st.markdown("# 📋 Dokumentacja systemu DataLab")
    st.markdown("---")

    st.markdown("""
## 1. Opis systemu

**DataLab** to modułowa aplikacja webowa napisana w języku Python z wykorzystaniem frameworka **Streamlit**. Służy do interaktywnego wczytywania, przetwarzania, transformowania i wizualizacji danych tabelarycznych.

System zaprojektowany jest z myślą o rozbudowie – każdy moduł jest niezależny i może być rozwijany osobno.

---

## 2. Moduły systemu

---

### 2.1 Wczytywanie danych

Aplikacja obsługuje trzy metody wczytywania danych:

#### a) Plik tekstowy
- Obsługiwane separatory: **spacja**, **tabulacja (`\\t`)**, **średnik (`;`)** – wykrywane automatycznie
- Format: same dane, bez metainformacji (bez liczby wierszy/kolumn)
- Dane mogą być **tekstowe lub numeryczne** (konwersja automatyczna)
- Opcjonalny **wiersz nagłówkowy** z nazwami kolumn
- Linie zaczynające się od `#` są **ignorowane** (komentarze)

#### b) Plik Excel (.xlsx / .xls)
- Wczytywanie przez bibliotekę **openpyxl**
- Możliwość wyboru arkusza (nazwa lub numer, licząc od 0)
- Opcjonalny wiersz nagłówkowy

#### c) Wklejanie danych z Excela
- Kopiuj komórki w Excelu (Ctrl+C), wklej do pola tekstowego
- Excel kopiuje dane z separatorem tabulacji – wykrywane automatycznie

---

### 2.2 Edycja danych
- Wczytana tabela wyświetlana jako **edytowalna siatka** (`st.data_editor`)
- Każda **komórka jest bezpośrednio edytowalna** – kliknij komórkę, wpisz wartość, zatwierdź Enter
- Można dodawać/usuwać wiersze
- Zmiany są zachowywane w sesji; można pobrać wynikowy CSV

---

### 2.3 Transformacje

#### a) Zamiana tekstu na liczby
Kolumny z wartościami tekstowymi (np. `klasa1`, `klasa2`, `klasa3`) są kodowane jako kolejne liczby całkowite:

- **Kolejność alfabetyczna** – `klasa1 → 1`, `klasa2 → 2`, `klasa3 → 3`
- **Kolejność wystąpienia** – według pierwszego pojawienia się w danych

Mapowanie jest wyświetlane użytkownikowi w postaci tabeli.

#### b) Dyskretyzacja
Zmienną ciągłą dzielimy na **n równych przedziałów** (equal-width binning):

```
szerokość przedziału: w = (max − min) / n
```

**Konwencja domykania przedziałów:**
- Przedział 1 (pierwszy): **[min, min+w]** – domknięty obustronnie (punkt graniczny trafia do pierwszego binu)
- Przedziały 2..n: **(min+(k−1)·w, min+k·w]** – domknięte prawostronnie

Wynikowe wartości to numery przedziałów: 1, 2, ..., n.

#### c) Standaryzacja (Z-score)

Przekształcenie każdej wartości według wzoru:

```
z = (x - x̄) / σ
```

gdzie:
- `x̄ = (1/n) · Σxᵢ` – średnia arytmetyczna
- `σ = sqrt((1/n) · Σ(xᵢ − x̄)²)` – odchylenie standardowe populacji

**Uwaga:** Wzory zaimplementowane ręcznie bez użycia gotowych funkcji bibliotecznych.

Po standaryzacji: średnia ≈ 0, odchylenie std ≈ 1.

#### d) Zmiana zakresu wartości

Liniowe przekształcenie z oryginalnego zakresu `<min, max>` na zakres `<a, b>` zadany przez użytkownika:

```
x' = a + (x − min) · (b − a) / (max − min)
```

Użytkownik podaje wartości `a` i `b`; wymagane `a < b`.

#### e) Podświetlanie wartości ekstremalnych

Dla wybranej kolumny i zadanego procentu `p`:
- Wyróżniane są **dolne p%** wartości (kolor niebieski)
- Wyróżniane są **górne p%** wartości (kolor czerwony)

Liczba podświetlanych wierszy: `k = ⌈n · p / 100⌉`.

---

### 2.4 Wykresy

#### Wykres 2D (rozrzutu)
- Dwuwymiarowy wykres punktowy (scatter plot)
- Osie X i Y wybierane spośród kolumn numerycznych
- **Opcja klas:** po włączeniu, punkty kolorowane i oznaczane znacznikami według wybranej kolumny klas

#### Wykres 3D
- Trójwymiarowy wykres punktowy (3D scatter)
- Osie X, Y, Z wybierane spośród kolumn numerycznych
- Analogiczna opcja kolorowania wg klas

#### Kolory klas (stałe, odtwarzalne)

| Klasa | Kolor     | Kod hex   |
|-------|-----------|-----------|
| 1     | czerwony  | `#E74C3C` |
| 2     | niebieski | `#3498DB` |
| 3     | zielony   | `#2ECC71` |
| 4     | pomarańczowy | `#F39C12` |
| 5     | fioletowy | `#9B59B6` |
| 6     | turkusowy | `#1ABC9C` |
| 7     | ciemnopomarańczowy | `#E67E22` |
| 8     | grafitowy | `#34495E` |
| 9     | różowy    | `#E91E63` |
| 10    | jasnoniebieski | `#00BCD4` |

Przy > 10 klasach kolory są cyklicznie powtarzane.

---

### 2.5 Klasyfikacja

Moduł klasyfikacji obsługuje dwa tryby pracy oraz pięć metod klasyfikacji zaimplementowanych ręcznie bez użycia zewnętrznych bibliotek ML.

#### Dane wejściowe
- Zbiór danych załadowany w module **Wczytaj dane**
- Użytkownik wskazuje **kolumnę decyzyjną** (klasę) — może być tekstowa lub numeryczna
- Pozostałe kolumny numeryczne traktowane są jako atrybuty

#### Tryb 1 — Klasyfikacja nowego obiektu
Użytkownik wprowadza wartości atrybutów dla nowego obiektu. Wyniki prezentowane są na dwa sposoby:
1. Decyzja każdej aktywnej metody osobno
2. Decyzja finalna — **głosowanie większościowe** (majority vote) spośród aktywnych metod

#### Tryb 2 — Ocena jakości (Leave-One-Out)
Dla każdego obiektu ze zbioru:
- trenujemy model na pozostałych N−1 obiektach,
- klasyfikujemy pominięty obiekt,
- liczymy ułamek poprawnych decyzji.

```
jakość = liczba_poprawnie_zaklasyfikowanych / liczba_wszystkich_obiektów
```

#### a) k-NN (k Najbliższych Sąsiadów)
Klasyfikuje nowy obiekt na podstawie klas k najbliższych punktów treningowych.

Wspierane metryki odległości:

```
euklidesowa:  d(a, b) = sqrt( Σ(aᵢ − bᵢ)² )
Manhattan:    d(a, b) = Σ|aᵢ − bᵢ|
```

Remis przy głosowaniu: wygrywa klasa o mniejszej średniej odległości wśród k sąsiadów.

| Parametr | Zakres | Domyślnie |
|---|---|---|
| k (liczba sąsiadów) | 1 – 20 | 3 |
| Metryka odległości | euklidesowa / manhattan | euklidesowa |

#### b) Naiwny Bayes (Gaussian Naive Bayes)
Klasyfikuje na podstawie wzoru Bayesa przy założeniu niezależności atrybutów i rozkładu gaussowskiego.

```
P(klasa | x) ∝ P(klasa) · Π P(xᵢ | klasa)

P(xᵢ | klasa) = exp(−½·((xᵢ−μ)/σ)²) / (σ·√(2π))
```

Logarytmowanie prawdopodobieństw zapobiega underflow przy wielu atrybutach.

| Parametr | Opis | Domyślnie |
|---|---|---|
| Epsilon | Minimalny próg wariancji (stabilizacja numeryczna) | 1e-6 |

#### c) Drzewo decyzyjne (CART / ID3)
Rekurencyjnie dzieli przestrzeń na regiony zgodnie z kryterium entropii (zysk informacji):

```
H(y) = −Σ p(klasa) · log₂(p(klasa))

IG(y, podział) = H(y) − (n_lewa/n)·H(y_lewa) − (n_prawa/n)·H(y_prawa)
```

Na każdym węźle szukany jest podział binarny (próg na kolumnie) maksymalizujący IG.

| Parametr | Zakres | Domyślnie |
|---|---|---|
| Maksymalna głębokość | 1 – 20 | 5 |
| Min. obiektów do podziału węzła | 2 – 20 | 2 |

#### d) Las losowy (Random Forest)
Ensemble N drzew decyzyjnych, każde trenowane na niezależnej próbce bootstrapowej (losowanie ze zwracaniem). Klasyfikacja finalna to głosowanie większościowe drzew.

| Parametr | Zakres | Domyślnie |
|---|---|---|
| Liczba drzew | 3 – 30 | 10 |
| Maksymalna głębokość drzewa | 1 – 15 | 4 |
| Min. obiektów do podziału węzła | 2 – 20 | 2 |

#### e) Regresja logistyczna (One-vs-Rest)
Dla każdej klasy uczy binarny klasyfikator metodą gradientowego spadku na funkcji sigmoid:

```
σ(z) = 1 / (1 + e^(−z))

Δw = −η · (1/n) · Σ(ŷᵢ − yᵢ) · xᵢ
```

Wieloklasowa predykcja: klasa z najwyższą wartością sigmoid spośród wszystkich klasyfikatorów binarnych (strategia One-vs-Rest).

| Parametr | Zakres | Domyślnie |
|---|---|---|
| Współczynnik uczenia (η) | 0.0001 – 1.0 | 0.1 |
| Liczba iteracji | 10 – 5000 | 500 |
| Tolerancja zbieżności | 1e-8 – 0.1 | 1e-4 |

**Uwaga:** Wszystkie algorytmy zaimplementowane ręcznie bez użycia zewnętrznych bibliotek ML (scikit-learn).

---

### 2.6 Klasyfikator własny — hiperpłaszczyzny równoległe do osi

Algorytm rekurencyjnie dzieli przestrzeń atrybutów za pomocą hiperpłaszczyzn
równoległych do osi, opisując każdy obszar przestrzeni wektorem binarnym.

#### Dane wejściowe
- Zbiór danych załadowany w module **Wczytaj dane**
- Użytkownik wskazuje **kolumnę decyzyjną** — musi zawierać co najmniej 2 klasy
- Pozostałe kolumny numeryczne są atrybutami

#### Algorytm

Na każdym kroku szukamy hiperpłaszczyzny (osio-równoległej) najlepiej
oddzielającej elementy jednej klasy:

```
Dane: zbiór aktywny A (na początku = cały zbiór)

Powtarzaj (maks. k iteracji):
  1. Dla każdego atrybutu cᵢ i każdego progu t:
       Oceń strony: {x ∈ A | xᵢ > t} i {x ∈ A | xᵢ ≤ t}
       Wynik = max liczba punktów tej samej klasy na danej stronie
  2. Wybierz najlepszy podział (max wynik)
  3. Strona z max. elementami jednej klasy → „odcięta" (bit = 1)
     Pozostałe punkty aktywne → bit = 0
  4. Usuń odciętą grupę ze zbioru aktywnego A
  Aż A = ∅ lub brak postępu
```

Każdy punkt oryginalny otrzymuje wektor binarny długości k, gdzie:
- `bit[j] = 1` — punkt był odcięty w kroku j
- `bit[j] = 0` — punkt nie był odcięty w kroku j

Cel algorytmu: jak najkrótszy wektor binarny opisujący przestrzeń.

#### Weryfikacja separowalności liniowej

Po transformacji sprawdzamy, czy każdy unikalny wektor binarny odpowiada
dokładnie jednej klasie:

```
separowalne liniowo ⟺
  dla każdego kodu c: {klasa(x) | wektor(x) = c} zawiera dokładnie 1 element
```

#### Nowy zbiór danych

Transformacja zastępuje oryginalne wartości atrybutów wektorami binarnymi:

| b1 | b2 | … | bk | klasa |
|----|----|---|----|-------|
| 1  | 0  | … | 0  | A     |
| 0  | 1  | … | 0  | B     |
| 0  | 0  | … | 0  | A     |

Nowy zbiór można pobrać w formacie TXT (separator tabulatora).

#### Parametry

| Parametr | Zakres | Domyślnie |
|---|---|---|
| Maks. iteracji (hiperpłaszczyzn) | 5 – 200 | 50 |

**Uwaga:** Algorytm zaimplementowany ręcznie bez użycia bibliotek ML.

---

## 3. Wymagania techniczne

| Pakiet | Wersja minimalna | Zastosowanie |
|--------|-----------------|--------------|
| Python | ≥ 3.10 | Język programowania |
| streamlit | ≥ 1.30 | Framework webowy |
| pandas | ≥ 2.0 | Obsługa tabel danych |
| numpy | ≥ 1.24 | Obliczenia numeryczne |
| plotly | ≥ 5.18 | Wykresy interaktywne |
| openpyxl | ≥ 3.1 | Obsługa plików Excel |

---

## 4. Uruchamianie

```bash
pip install streamlit pandas numpy plotly openpyxl
streamlit run app.py
```

Aplikacja uruchomi się w przeglądarce pod adresem `http://localhost:8501`.

---

## 5. Przykładowy format pliku wejściowego

```
# To jest komentarz
wiek;wzrost;klasa
25;175;A
30;180;B
22;165;A
# kolejny komentarz
28;172;C
```

---

    """)
