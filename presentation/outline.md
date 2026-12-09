# CarValueAI — plan prezentacji

Plan na 12–14 minut, 10 slajdów. Trzy części odpowiadają modułom projektu;
podział nie przypisuje osób. Próba zespołowa z pomiarem czasu pozostaje do wykonania.

| Slajd | Temat i najważniejsze punkty | Materiał | Czas |
|---|---|---|---|
| 1 | CarValueAI: estymacja historycznych cen ofertowych w PLN, akademickie MVP | Formularz aplikacji | 0:30 |
| 2 | Problem regresji: sześć cech → cena; porównanie z ogłoszeniem | Lista cech w README | 0:45 |
| 3 | Car Prices Poland v1, styczeń 2022; deklaracja CC0 w audycie źródła; 109 696 oczyszczonych rekordów | docs/data.md, reports/ml/dataset_provenance.json | 1:00 |
| 4 | Czyszczenie, duplikaty, silniki elektryczne i EDA | reports/eda/price_distribution.png, price_vs_year.png, price_by_fuel.png | 1:30 |
| 5 | Pipeline, ColumnTransformer, imputacja, one-hot; grupy identycznych cech, seed 42, treningowe 3-fold CV | docs/architecture.md, docs/machine-learning.md | 1:30 |
| 6 | Pięć modeli i wybór według CV MAE; wynik testowy nie wybiera modelu | reports/ml/model_comparison.png, tabela README | 1:15 |
| 7 | Random Forest: MAE 9823,32 zł, RMSE 20 242,08 zł, R² 0,9401; duże błędy są możliwe | reports/ml/residuals.png | 1:15 |
| 8 | Dane → trening → komplet artefaktów → funkcja predykcji → Streamlit | Diagram w docs/architecture.md | 0:45 |
| 9 | Pokaz formularza, rzeczywistej predykcji, porównania i zmiany przebiegu | presentation/demo-script.md | 2:30 |
| 10 | Ograniczenia, weryfikacja integracji i wnioski | Sekcja Limitations w README | 1:00 |

## Część 1 — Data Engineering & EDA (około 4 minut)

Wyjaśnić znaczenie cech i jednostek: rok, km, cm³, PLN. Cena jest targetem,
nigdy cechą predykcyjną. Surowe nagłówki są mapowane deterministycznie.
Audyt modułu danych odnotował 117 927 surowych rekordów, usunięcie 375 błędnych
pojemności oraz 7856 duplikatów. Elektryczne samochody zachowują poprawne zero cm³.

Pokazać 2–3 istniejące wykresy. EDA opisuje cały oczyszczony zbiór, dlatego nie
przedstawiać go jako niezależnej walidacji modelu ani analizy wyłącznie treningowej.
Źródło i licencję przywołać jako deklarację wydawcy Kaggle. 9 grudnia ponownie
pobrano oryginał, zweryfikowano checksum i odtworzono identyczny oczyszczony CSV.

## Część 2 — Machine Learning & Model Evaluation (około 4 minut)

Porównać Dummy median, Linear Regression, Decision Tree, Random Forest i Gradient
Boosting. Wyjaśnić MAE jako główne kryterium: średnia bezwzględna różnica w złotych.
MSE ma jednostkę PLN²; RMSE mocniej uwidacznia duże błędy; R² może być ujemne.

Podkreślić wspólne grupy/foldy, 87 601 wierszy treningowych i 22 095 testowych.
Identyczne sześciopolowe wejścia nie przechodzą między treningiem a testem ani
między foldami, nawet gdy ceny są różne. Nie znamy identyfikatorów aut, więc nie
wykryjemy wszystkich powtórnych ogłoszeń.

Wybrano Random Forest: CV MAE 10 124,67 zł. Wyniki testowe są podane oddzielnie
w README. Nie dostrajano modeli do testu. Zapisany pipeline pozostaje dopasowany
do treningowych 80%, razem z preprocessingiem. Na wykresie reszt zwrócić uwagę na
pojedyncze duże odchylenia; MAE nie jest gwarancją błędu każdego samochodu.

## Część 3 — Application & Live Demo (około 4–5 minut)

Pokazać polski formularz, zależność marka–model, zakresy z metadanych i PLN.
Przejść główny scenariusz z demo-script.md; pokazać zmianę przebiegu oraz tabelę
pięciu modeli. Wyjaśnić bazę procentu: cena ogłoszenia. Różnica nie jest poradą
zakupową, a samochód z przykładu nie stanowi niezależnego pomiaru dokładności.

Zakończyć ograniczeniami: styczeń 2022, ceny ofertowe, tylko sześć cech, brak
gwarancji aktualnej wartości. Testy integracyjne korzystają z fixtures, natomiast
scenariusze demonstracji zostały obliczone rzeczywistym modelem. Odtworzenie danych jest potwierdzone. Instalacja na czysto wymaga Pythona 3.11,
którego nie ma na tym komputerze; lokalny pokaz korzysta ze zgodnego środowiska 3.14.

## Materiały i przygotowanie

- EDA: sześć PNG i eda_summary.md w reports/eda/.
- ML: lokalne model_comparison.png, residuals.png oraz experiment.json w reports/ml/.
- Artefakty: model.joblib, metrics.json, metadata.json w models/; nie dodawać do Git.
- Notebooki 01 i 02 nie mają zapisanych outputów wykonania. Notebook 02 zawiera
  jednak tabelę wcześniejszego rzeczywistego eksperymentu w Markdown; jej obecność
  nie jest dowodem ponownego wykonania komórek na komputerze prezentującym.
- Przed wystąpieniem wykonać próbę, sprawdzić dostępność lokalnych PNG/modelu oraz
  ponownie przejść formularz. Nie uruchamiać pełnego treningu podczas prezentacji.
