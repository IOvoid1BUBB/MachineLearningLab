# CarValueAI — plan implementacji MVP

**Przedmiot:** Uczenie Maszynowe · **Zespół:** 3 osoby · **Termin:** czwartek, 10.12.2026 · **Strefa czasu:** Europe/Warsaw

## 1. Wstęp i cel projektu

CarValueAI rozwiązuje problem regresji nadzorowanej: na podstawie sześciu cech samochodu przewiduje ciągłą wartość ceny w PLN. Celem akademickim jest przedstawienie kompletnego procesu: przygotowania danych, analizy, porównania modeli, rzetelnej ewaluacji i wykorzystania zapisanego modelu w aplikacji.

MVP obejmuje polski formularz parametrów pojazdu, predykcję, opcjonalne wprowadzenie ceny ogłoszenia oraz porównanie jej z predykcją. Prosty widok wyników prezentuje rzeczywiste metryki modeli. Aplikacja działa lokalnie na CPU. Poza zakresem pozostają wdrożenie publiczne, baza danych, konta użytkowników, osobny backend, Docker, integracje API i rozbudowany dashboard.

**Interpretacja:** wynik jest oszacowaniem historycznej ceny ogłoszeniowej, a nie aktualnej wartości rynkowej ani ceny transakcyjnej. Informacja ta musi być widoczna przy wyniku i w README.

### Stan początkowy i zgodność z GitHub — kontrola 07.12.2026

- Repozytorium: [IOvoid1BUBB/MachineLearningLab](https://github.com/IOvoid1BUBB/MachineLearningLab). Właściwy lokalny klon jest pusty, zawiera wyłącznie `.git`, nie ma commitów i wskazuje branch `task0.1`. Ten dokument nie zmienia brancha ani nie inicjuje implementacji.
- Istnieje **5 aktywnych issues** odpowiadających obszarom 0–4; wcześniejsze 22 drobne issues zamknięto jako zastąpione. Ich zamknięcie nie oznacza wykonania kodu.
- [GitHub Project CarValueAI](https://github.com/orgs/IOvoid1BUBB/projects/5) pozostaje miejscem śledzenia realizacji. Ponowny odczyt jego pól przez CLI jest niedostępny z powodu braku `read:project`; zapis ostatnich zmian widoków nie jest tu uznawany za potwierdzony.
- Niniejsze Task X.Y to **checklisty dokumentu wewnątrz pięciu istniejących issues**, nie propozycja tworzenia kolejnych issues ani odwzorowanie numerów zamkniętych zgłoszeń.
- Bieżące wymaganie ogranicza obowiązkowe modele do czterech. Gradient Boosting, wymieniony jeszcze w opisie issue #3, staje się rozszerzeniem opcjonalnym; nullable pojemność silnika doprecyzowuje wcześniejszy kontrakt. Issues nie są modyfikowane na etapie pisania dokumentu; koordynator uzgadnia te dwie różnice przy rozpoczęciu prac.

### Weryfikacja zbioru danych

Źródłem jest [Car Prices Poland — Aleksandr Glotov, Kaggle](https://www.kaggle.com/datasets/aleksandrglotov/car-prices-poland). [Publiczne metadane oryginału](https://www.kaggle.com/api/v1/datasets/view/aleksandrglotov/car-prices-poland) deklarują **CC0: Public Domain**, wersję 1 oraz zebranie ogłoszeń w styczniu 2022 r. Jest to deklaracja publikującego zbiór, a nie samodzielny audyt praw do pierwotnego serwisu ogłoszeniowego.

Podczas przygotowania planu skutecznie odczytano [archiwum wersji 1](https://www.kaggle.com/api/v1/datasets/download/aleksandrglotov/car-prices-poland?datasetVersionNumber=1) wyłącznie w pamięci, bez zapisu datasetu w repozytorium. Zawiera plik `Car_Prices_Poland_Kaggle.csv`, **117 927 rekordów**, roczniki **1945–2022** oraz nagłówek:

```text
(pusta nazwa indeksu),mark,model,generation_name,year,mileage,vol_engine,fuel,city,province,price
```

SHA-256 zawartości CSV: `bc21a10a36453c0374f2a175f9afe2ec2a64b8127a3fb33e5e476b9e81032641`.

[Mirror Hugging Face](https://huggingface.co/datasets/jason1966/aleksandrglotov_car-prices-poland) udostępnia podgląd zgodnych kolumn, ale oznacza licencję jako `unknown`. Podstawą dokumentowania licencji jest oryginał Kaggle. Osoba 1 zapisuje źródło, wersję, datę pobrania, deklarację licencji i checksum w dokumentacji danych oraz ponownie sprawdza pobrany plik. Jednostki docelowe to PLN, km i cm³; przed treningiem należy potwierdzić ich interpretację i spójność wartości. Nagłówek nie zawiera jawnych jednostek ani daty każdego ogłoszenia.

## 2. Architektura i stos technologiczny

| Technologia | Zastosowanie |
|---|---|
| Python 3.11+ | Główny język programowania; wspólna wersja 3.11 dla MVP |
| Pandas, NumPy | Przetwarzanie i analiza danych |
| Scikit-learn | Preprocessing, trening i ewaluacja modeli |
| Matplotlib, Seaborn | Wykresy danych i wyników |
| Joblib | Zapis i odczyt kompletnego pipeline'u |
| Streamlit | Lokalny interfejs aplikacji |
| Pytest | Podstawowe testy modułów i kontraktów |
| Ruff | Kontrola jakości kodu |
| Git, GitHub | Kontrola wersji, issues i tablica projektu |

```mermaid
flowchart LR
    A[Raw Dataset] --> B[Data Cleaning]
    B --> C[Model Training]
    C --> D[Model Evaluation]
    D --> E[Saved Model]
    E --> F[Streamlit Application]
```

Diagram przedstawia przepływ artefaktów. Wybór modelu odbywa się w walidacji treningowej, przed końcową ewaluacją testową. Trening jest uruchamiany osobno; aplikacja wyłącznie ładuje gotowe artefakty i wykonuje predykcję w tym samym procesie.

```text
MachineLearningLab/
├── IMPLEMENTATION_PLAN.md
├── AGENTS.md
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── .github/workflows/ci.yml
├── app.py
├── src/
│   ├── __init__.py
│   ├── data/                 # loader.py, cleaner.py, analysis.py
│   ├── ml/                   # preprocessing.py, train.py, evaluate.py, predict.py
│   └── ui/                   # components.py, validation.py, charts.py
├── data/
│   ├── raw/                  # oryginał, poza historią Git
│   └── processed/            # cars_clean.csv, poza historią Git
├── models/                   # model.joblib, metrics.json, metadata.json
├── reports/
│   ├── eda/
│   └── ml/
├── assets/
├── tests/
│   ├── fixtures/             # małe dane syntetyczne, jawnie oznaczone
│   ├── data/
│   ├── ml/
│   └── ui/
└── docs/                     # data-contract.md, data.md, machine-learning.md, application.md
```

Pakiety `src/data`, `src/ml` i `src/ui` otrzymują `__init__.py`. Jeden plik zależności i konfiguracja w `pyproject.toml` wystarczą. Notebook nie jest wymaganym artefaktem: można zachować analizę w skrypcie i krótkim raporcie. Podstawowe CI uruchamia Pytest i Ruff na małych fixtures, bez pełnego treningu i pobierania datasetu.

## 3. Podział odpowiedzialności

| Rola | Branch przygotowywany przez człowieka | Wyłączny zakres zmian |
|---|---|---|
| Osoba 1 — Data Engineer & Data Analyst | `feature/data-engineering` | `src/data/`, `data/`, `reports/eda/`, `tests/data/`, `docs/data.md` |
| Osoba 2 — Machine Learning Engineer, `@Jay-S99` | `feature/machine-learning` | `src/ml/`, `models/`, `reports/ml/`, `tests/ml/`, `docs/machine-learning.md` |
| Osoba 3 — Application & UI Developer | `feature/application` | `app.py`, `src/ui/`, `assets/`, `tests/ui/`, `docs/application.md` |
| Koordynator — jedna wybrana osoba z zespołu | `chore/project-setup` | Wspólna konfiguracja, README, AGENTS.md, kontrakt, fixtures, CI i integracja |

Loginów Osób 1 i 3 nie potwierdzono; pozostają oznaczenia ról, bez arbitralnych przypisań. Koordynator nie jest czwartą osobą. Współdzielone pliki edytuje tylko on, a zmiany modułów podczas integracji wykonują ich właściciele. Ta polskojęzyczna specyfikacja stanowi zamówiony wyjątek od angielskiego języka pozostałej dokumentacji technicznej.

Po zatwierdzeniu Task 0.2 ML pracuje na fixture CSV, UI na mocku predykcji i przykładowych metadanych, a moduł danych na oryginale. Pozwala to rozpocząć trzy strumienie równolegle. Późniejsze zmiany kontraktu wymagają krótkiego uzgodnienia z pozostałymi właścicielami.

## 4. Szczegółowy backlog zadań

Wszystkie pozycje są planem, a nie potwierdzeniem wykonania. Priorytet obowiązkowych elementów: P0. W każdym zadaniu wskazano właściciela, rezultat i warunek odbioru.

### Epic 0 — Project Setup · [issue #1](https://github.com/IOvoid1BUBB/MachineLearningLab/issues/1)

- [ ] **Task 0.1 — Struktura, zależności i konfiguracja.** Koordynator przygotowuje katalogi, wspólną wersję Pythona i `.gitignore`. **Rezultat/odbiór:** instalacja w czystym środowisku działa, a dataset, model, cache i sekrety są wykluczone z Git.
- [ ] **Task 0.2 — Kontrakty i fixtures.** Koordynator z właścicielami zatwierdza CSV, predykcję, metryki i metadane. **Rezultat/odbiór:** mały syntetyczny CSV, mock i metadane pozwalają rozpocząć ML i UI bez oczekiwania na realne artefakty.
- [ ] **Task 0.3 — Zasady pracy i weryfikacja.** Koordynator przygotowuje AGENTS.md, podstawowy README, Pytest, Ruff i proste CI. **Rezultat/odbiór:** znane są zakresy plików i komendy; kontrole fixtures przechodzą bez pełnego datasetu.

### Epic 1 — Data Engineering & EDA · [issue #2](https://github.com/IOvoid1BUBB/MachineLearningLab/issues/2)

- [ ] **Task 1.1 — Źródło i audyt danych.** Osoba 1 pobiera oryginał i sprawdza licencję, checksum, nagłówek, jednostki, braki i zakresy. **Rezultat/odbiór:** `docs/data.md` wskazuje źródło i rzeczywisty stan pliku, bez niepotwierdzonych założeń.
- [ ] **Task 1.2 — Czyszczenie i normalizacja.** Osoba 1 mapuje kolumny, usuwa powtórzenia i błędne rekordy oraz dokumentuje obsługę braków. **Rezultat/odbiór:** proces jest powtarzalny, raportuje liczbę zmian i zachowuje poprawne samochody elektryczne; imputacja uczona z danych pozostaje w ML.
- [ ] **Task 1.3 — Podstawowe EDA.** Osoba 1 przygotowuje rozkład cen, średnie/mediany marek, zależność ceny od rocznika i przebiegu, porównanie paliw oraz korelacje numeryczne. **Rezultat/odbiór:** czytelne wykresy w `reports/eda/`, jednostki, liczebności i krótkie wnioski oparte na danych treningowych.
- [ ] **Task 1.4 — Eksport i testy danych.** Osoba 1 eksportuje `cars_clean.csv` i testuje schemat, duplikaty oraz błędne/brakujące wartości. **Rezultat/odbiór:** CSV spełnia sekcję 5, powstaje audyt liczby wierszy i instrukcja odtworzenia; plik trafia do Osoby 2 bez dodawania go do historii Git.

### Epic 2 — Machine Learning · [issue #3](https://github.com/IOvoid1BUBB/MachineLearningLab/issues/3)

- [ ] **Task 2.1 — Preprocessing i podział.** Osoba 2 tworzy `ColumnTransformer`, `Pipeline` oraz split 80/20 z `random_state=42`. **Rezultat/odbiór:** preprocessing uczy się wyłącznie na treningu; test obejmuje braki, nieznane kategorie i brak identycznych duplikatów między częściami.
- [ ] **Task 2.2 — Cztery modele.** Osoba 2 trenuje Dummy Regressor, Linear Regression, Decision Tree i Random Forest. **Rezultat/odbiór:** wszystkie korzystają z tych samych danych i protokołu walidacji; rzeczywiste eksperymenty rozpoczynają się po Task 1.4.
- [ ] **Task 2.3 — Porównanie i wykresy.** Osoba 2 porównuje walidacyjne MAE, RMSE i R² oraz dokumentuje wybór według MAE. **Rezultat/odbiór:** raport zawiera rzeczywiste wyniki, baseline i po zamrożeniu wyboru końcowe wyniki testowe oraz wykres predykcja–prawda i reszt.
- [ ] **Task 2.4 — Zapis najlepszego pipeline'u.** Osoba 2 zapisuje `model.joblib`, `metrics.json` i `metadata.json`. **Rezultat/odbiór:** artefakty mają wspólną wersję, identyfikują dataset/protokół, a predykcja przed i po odczycie modelu jest zgodna numerycznie.
- [ ] **Task 2.5 — Predykcja i testy ML.** Osoba 2 implementuje `predict_price(car_data: dict) -> float`. **Rezultat/odbiór:** zwraca skończoną dodatnią cenę PLN albo czytelny błąd; testy obejmują kontrakt, zapis/odczyt i błędne wejście, a dokumentacja podaje komendę treningu.

**Opcjonalne:** Gradient Boosting i mały tuning CV wyłącznie po działającej integracji i przy zachowaniu tego samego protokołu ewaluacji. Brak czasu oznacza ich pominięcie, bez wpływu na kompletność MVP.

### Epic 3 — Application & UI · [issue #4](https://github.com/IOvoid1BUBB/MachineLearningLab/issues/4)

- [ ] **Task 3.1 — Formularz Streamlit.** Osoba 3 tworzy estetyczny ekran z sześcioma polami, polskimi etykietami i jednostkami. **Rezultat/odbiór:** czytelny układ, kategorie z metadanych, właściwe modele dla wybranej marki; bez dodatkowego frameworka UI.
- [ ] **Task 3.2 — Walidacja i predykcja.** Osoba 3 sprawdza wymagane dane, zakresy i spójność pól, następnie wywołuje wspólny interfejs. **Rezultat/odbiór:** błędne wejście nie uruchamia predykcji; po Task 2.5 rzeczywisty model zastępuje mock bez zmiany formularza.
- [ ] **Task 3.3 — Wynik i porównanie ceny.** Osoba 3 wyświetla predykcję, cenę ogłoszenia oraz różnicę kwotową i procentową. **Rezultat/odbiór:** wzór i znaki są poprawne, porównanie jest opcjonalne, a komunikat wyjaśnia historyczny charakter wyceny.
- [ ] **Task 3.4 — Wyniki, błędy i testy UI.** Osoba 3 pokazuje proste porównanie modeli z `metrics.json` i obsługuje brak/uszkodzenie artefaktów. **Rezultat/odbiór:** podstawowe testy formularza, porównania i błędów przechodzą; brak artefaktu nie jest ukrywany fikcyjnym wynikiem.

### Epic 4 — Integration & Finalization · [issue #5](https://github.com/IOvoid1BUBB/MachineLearningLab/issues/5)

- [ ] **Task 4.1 — Integracja i rzeczywisty trening.** Cały zespół pod nadzorem koordynatora łączy dane, ML i UI. **Rezultat/odbiór:** działają zgodne artefakty wytrenowane na oryginalnym zbiorze, aplikacja zwraca rzeczywistą predykcję, a mocki są wyłączone.
- [ ] **Task 4.2 — Testy i kontrola jakości.** Właściciele modułów uruchamiają Pytest i Ruff, koordynator sprawdza całą aplikację. **Rezultat/odbiór:** kontrole przechodzą, smoke test obejmuje poprawny rekord, błędne dane i brak modelu; wyniki weryfikacji są zapisane.
- [ ] **Task 4.3 — README i uruchomienie.** Koordynator scala instrukcje dostarczone przez trzy osoby. **Rezultat/odbiór:** README pozwala odtworzyć instalację, pobranie danych, czyszczenie, trening, testy i start aplikacji w czystym środowisku.
- [ ] **Task 4.4 — Prezentacja i demonstracja.** Cały zespół przygotowuje krótkie wystąpienie: Osoba 1 — dane/EDA, Osoba 2 — modele/metryki, Osoba 3 — aplikacja/demo. **Rezultat/odbiór:** próba 9 grudnia, działający lokalny pokaz i kopia wyników lub nagranie faktycznego uruchomienia na wypadek problemów technicznych.

Zależności: Epic 0 odblokowuje równoległą pracę Epic 1–3. Task 1.4 dostarcza dane do realnego treningu, Task 2.4–2.5 dostarcza artefakty do UI. Epic 4 wymaga gotowych trzech modułów; materiały prezentacji mogą powstawać wcześniej.

## 5. Wspólne kontrakty

### Dane

| Pole docelowe | Typ | Znaczenie / kolumna źródłowa |
|---|---|---|
| `brand` | string | Marka; `mark` |
| `model` | string | Model; `model` |
| `year` | integer | Rok produkcji; `year` |
| `mileage_km` | integer | Przebieg w km; `mileage` |
| `engine_capacity_cm3` | integer / nullable | Pojemność w cm³; `vol_engine` |
| `fuel_type` | string | Rodzaj paliwa; `fuel` |
| `price_pln` | float | Historyczna cena ogłoszenia; `price` |

Wszystkie siedem pól ma odpowiedniki w odczytanym CSV. Surowe `price` jest całkowitoliczbowe, ale kontrakt dopuszcza `float`. Pustą kolumnę indeksu (po odczycie Pandas zwykle `Unnamed: 0`) oraz `generation_name`, `city`, `province` pomijamy w MVP. CSV wynikowy: UTF-8, separator przecinek, kropka dziesiętna, dokładnie powyższa kolejność kolumn, nagłówek, bez indeksu; pustą pojemność zapisujemy jako pustą komórkę.

Usuwamy brakujący/niedodatni target i rekordy z brakującymi wymaganymi polami, niecałkowitym lub ujemnym przebiegiem oraz nieprawidłowym rokiem. Reguły roku odnoszą się do okresu zbioru, nie do bieżącego roku 2026. Kategorie normalizujemy deterministycznie; nie zgadujemy paliwa/modelu. Brak pojemności zachowujemy do imputacji treningowej. Zero pojemności może być poprawne dla auta elektrycznego; dla silnika spalinowego wymaga oznaczenia braku albo wykluczenia według udokumentowanej reguły. Nie stosujemy globalnych progów cen wyuczonych z całego zbioru.

### Predykcja i artefakty

```python
def predict_price(car_data: dict) -> float:
    ...
```

Wejście zawiera sześć cech, bez `price_pln`; pojemność może mieć wartość `None`. Klucze, liczby i zgodność marka–model są walidowane. Funkcja z `src/ml/predict.py` zwraca dodatnią, skończoną cenę w PLN. Błędne dane powodują `ValueError`, brak modelu `FileNotFoundError`, a niezgodność/uszkodzenie artefaktu czytelny `RuntimeError`. UI tłumaczy te przypadki na polskie komunikaty. Nie zastępujemy błędnego wyniku arbitralną ceną.

| Artefakt | Producent → odbiorca | Minimalna zawartość |
|---|---|---|
| `data/processed/cars_clean.csv` | Dane → ML | Uzgodnione cechy i target; provenance/checksum w dokumentacji |
| `models/model.joblib` | ML → predykcja | Dopasowany kompletny pipeline: preprocessing i regresor |
| `models/metrics.json` | ML → UI/raport | `schema_version`, `artifact_version`, `selected_model`, `selection_metric`, `random_state`, `test_size`, liczebności; dla każdego modelu `validation` i `test`: `mae`, `rmse`, `r2` |
| `models/metadata.json` | ML → UI/predykcja | Te same wersje, uporządkowana lista cech i typów/nullability, kategorie, pary marka–model, zakresy wejścia z treningu, źródło/wersja/hash datasetu, okres danych, wersje bibliotek i opis ograniczeń |

JSON używa liczb skończonych; brak wyniku to jawne `null` ze wskazaniem powodu, nigdy zmyślona liczba. MAE/RMSE wyrażamy w PLN, R² jest bez jednostki. MSE można zachować dla zgodności z wcześniejszym issue, lecz nie jest dodatkowym kryterium wyboru ani obowiązkowym widokiem MVP.

Fixtures w `tests/fixtures/` są małe, syntetyczne i jawnie opisane jako testowe. Mock implementuje ten sam interfejs, ale jest używany tylko w testach lub oznaczonym trybie rozwoju. Finalny pokaz wymaga rzeczywistych danych i artefaktów. Aplikacja nie trenuje przy uruchomieniu, odczytuje wyłącznie zaufany lokalny plik Joblib i nie oferuje uploadu modeli.

## 6. Metodologia Machine Learning

1. **Oddzielenie testu:** po deterministycznym czyszczeniu i deduplikacji wykonujemy wspólny split 80/20 z `random_state=42`. Definicja duplikatu ignoruje indeks eksportowy i jest udokumentowana; identyczne obserwacje nie mogą występować po obu stronach. Brak identyfikatora pojazdu ogranicza możliwość wyeliminowania wszystkich powtórnych ogłoszeń — wskazujemy to w raporcie.
2. **EDA:** statystyki braków/schematu służą kontroli jakości. Analizę zależności, decyzje o cechach i interpretację modeli opieramy na części treningowej. Zestaw testowy nie służy do dobierania progów, cech ani parametrów.
3. **Preprocessing:** cechy numeryczne `year`, `mileage_km`, `engine_capacity_cm3` obsługuje imputacja medianą i skalowanie; kategoryczne `brand`, `model`, `fuel_type` — stała wartość dla braków i `OneHotEncoder(handle_unknown="ignore")`. `ColumnTransformer` jest wewnątrz każdego `Pipeline`; wszystkie dopasowania odbywają się na treningu lub treningowej części foldu.
4. **Modele:** baseline `DummyRegressor(strategy="median")`, `LinearRegression`, `DecisionTreeRegressor` i `RandomForestRegressor`. Modele losowe otrzymują seed 42. Random Forest zaczyna od ograniczonej liczby drzew, np. 100, i kontrolowanej głębokości/liści; parametry dokumentujemy. Celem jest ukończony eksperyment na CPU, nie szeroki przegląd konfiguracji.
5. **Walidacja i wybór:** stosujemy 3-fold CV na treningowych 80%, z tymi samymi foldami dla każdego modelu (`KFold`, shuffle, seed 42). Główne kryterium to najmniejsze średnie MAE; przy `neg_mean_absolute_error` odwracamy znak na potrzeby raportu. Pomocniczo raportujemy RMSE i R². Wybór i parametry zamrażamy przed odczytem wyników testowych.
6. **Końcowa ewaluacja:** dopasowujemy zamrożone pipeline'y na całych treningowych 80% i raportujemy MAE, RMSE oraz R² na wspólnych 20% testu. Wyniki testowe nie zmieniają zwycięzcy i nie uruchamiają kolejnego strojenia. Zapisany zwycięski pipeline pozostaje dopasowany do 80% danych; nie wykonujemy później nieudokumentowanego refitu na całym zbiorze.
7. **Rzetelność:** zapisujemy wersje bibliotek, checksum, seed, liczebności, parametry i komendy. Nie deklarujemy z góry docelowej dokładności, nie ukrywamy ujemnego R² ani braku poprawy nad baseline. Wykresy i metryki pochodzą z rzeczywistego uruchomienia. Zbiór historyczny i losowy split nie dowodzą skuteczności na rynku w 2026 roku.

Gradient Boosting oraz tuning na treningowym CV są opcjonalne. Jeżeli po poznaniu wyników testowych zespół zmieni model lub parametry, musi ujawnić ograniczenie niezależności oceny zamiast przedstawiać kolejne wyniki jako nietknięty test.

## 7. Git Workflow

Docelowe branche: `main`, `chore/project-setup`, `feature/data-engineering`, `feature/machine-learning`, `feature/application`. Repozytorium obecnie nie ma commitów ani utworzonego `main`; inicjalizację i docelowy układ branchy przygotowuje człowiek. Nie tworzymy dodatkowych branchy dla checklist.

Koordynator przygotowuje fundament na branchu setup. Po jego ręcznym zaakceptowaniu i scaleniu członkowie zespołu rozwijają trzy moduły. Integrację 9 grudnia prowadzi koordynator po sprawdzeniu kontraktów i testów; właściciele naprawiają swoje moduły. To workflow zespołu, nie upoważnienie agenta do operacji Git.

Statusy: **Backlog → Ready → In Progress → In Review → Done**. Ready oznacza spełniony kontrakt i warunki startu; In Review wymaga gotowych rezultatów i wyników kontroli; Done — akceptacji przez człowieka. Używamy istniejących issues #1–#5, etykiet właścicieli/strumieni/priorytetu i milestone'ów 7–10 grudnia. Nie odtwarzamy zamkniętych mikroissues.

- Właściciel zmienia tylko przypisane moduły; wspólne pliki zmienia koordynator.
- Kod, identyfikatory, nazwy plików i pozostała dokumentacja techniczna są angielskie; UI i ten plan są polskie.
- Commity człowieka są atomowe, po polsku i w czasie dokonanym, np. `Dodano walidację danych pojazdu`.
- Wszystkie komendy terminalowe zespołu są wykonywane w Bashu.
- Agent AI nie tworzy ani nie przełącza branchy, nie wykonuje commitów, pushy ani Pull Requestów i nie dodaje własnej atrybucji.
- Raw/processed CSV i wygenerowany `model.joblib` pozostają poza historią Git; małe metryki, metadane i wykresy można wersjonować po przeglądzie. README opisuje odtworzenie i lokalne przekazanie dużych artefaktów.

Docelowe podstawowe kontrole i start aplikacji, po przygotowaniu środowiska w Epic 0:

```bash
python -m pytest
python -m ruff check .
python -m streamlit run app.py
```

Dokładne komendy czyszczenia i treningu ustalają właściciele w swoich modułach i przekazują do README. Nie wymagamy dodatkowego narzędzia zarządzania zadaniami ani rozbudowanego systemu budowania.

## 8. Definition of Done

- [ ] Dataset został poprawnie przygotowany; źródło, licencja, schema i jednostki są udokumentowane.
- [ ] Przeprowadzono podstawową analizę danych.
- [ ] Wytrenowano i porównano cztery wymagane modele regresyjne z baseline.
- [ ] Wybór według walidacyjnego MAE poprzedzał końcową ewaluację testową.
- [ ] Zapisano najlepszy model wraz z preprocessingiem, metrykami i metadanymi.
- [ ] Aplikacja umożliwia uzyskanie predykcji ceny samochodu.
- [ ] Aplikacja umożliwia porównanie predykcji z ceną ogłoszeniową.
- [ ] Wyniki ewaluacji pochodzą z rzeczywistych eksperymentów; demo nie korzysta z mocka.
- [ ] Aplikacja informuje o historycznym charakterze danych.
- [ ] Podstawowe testy i weryfikacja Ruff przechodzą poprawnie.
- [ ] README umożliwia instalację i odtworzenie uruchomienia projektu.
- [ ] Wszystkie trzy moduły zostały zintegrowane i przeszły smoke test.
- [ ] Przygotowano i przećwiczono demonstrację projektu.

## 9. Zarządzanie ryzykiem

| Ryzyko | Mitygacja |
|---|---|
| Problemy z datasetem lub licencją mirrora | Pobranie oryginalnej wersji Kaggle; zapis deklaracji CC0, schematu i checksum przed treningiem |
| Data leakage lub powtórne ogłoszenia | Deduplikacja, odseparowany test, preprocessing wewnątrz pipeline'u i CV; jawne ograniczenia identyfikacji pojazdów |
| Długi czas treningu | Cztery podstawowe modele, 3-fold CV, ograniczone drzewa; rezygnacja z tuningu i Gradient Boosting |
| Konflikty Git | Rozdzielone katalogi; jeden właściciel wspólnej konfiguracji |
| Problemy integracyjne | Wczesny kontrakt i fixtures; wspólne wersje artefaktów; integracja 9 grudnia |
| Niedotrzymanie terminu | Najpierw pełny przepływ predykcji; prosty UI i raport, bez dodatkowych funkcji |
| Błędna interpretacja ceny lub awaria demo | Widoczne zastrzeżenie o danych historycznych; lokalne zaufane artefakty i kopia rzeczywistego pokazu |

## 10. Harmonogram

| Data | Priorytet i wynik dnia | Odpowiedzialność |
|---|---|---|
| **Poniedziałek, 7.12.2026** | Setup, kontrakty, fixtures, weryfikacja źródła i przygotowanie do równoległej pracy | Koordynator + akceptacja całego zespołu |
| **Wtorek, 8.12.2026** | Trzy moduły równolegle; oczyszczony CSV, pierwszy realny trening i działający formularz; przekazanie artefaktów najpóźniej pod koniec dnia | Osoby 1–3 |
| **Środa, 9.12.2026** | Rano integracja i końcowy trening; następnie testy/Ruff, README, prezentacja i próba demo; zamrożenie funkcjonalności | Cały zespół, prowadzi koordynator |
| **Czwartek, 10.12.2026** | Kontrola uruchomienia, demonstracja i zaliczenie; tylko poprawki blokujące pokaz | Cały zespół |

Plan zakłada trzy dni realizacji, 7–9 grudnia, oraz prezentację 10 grudnia. Rozszerzenia realizuje się tylko po spełnieniu Definition of Done i bez naruszania czasu próby demonstracji.
