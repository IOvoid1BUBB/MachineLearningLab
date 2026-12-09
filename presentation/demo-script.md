# CarValueAI — scenariusz demonstracji

Pokaz na około 2–3 minuty, po wcześniejszej próbie zespołowej. Wszystkie poniższe
predykcje obliczono 9 grudnia 2026 rzeczywistym lokalnym pipeline'em Random Forest.
To obserwacje z części treningowej: demonstrują działanie aplikacji, nie niezależną
dokładność modelu. Po ponownym treningu sprawdzić zgodność wyników i wersji.

## Przygotowanie przed pokazem

Z katalogu repozytorium w Git Bash aktywować istniejące środowisko:

```bash
source .venv/Scripts/activate
python -c 'from pathlib import Path; from src.ml.predict import _load_artifacts; p, m = _load_artifacts(Path("models")); assert m["dataset"]["synthetic"] is False; print(m["model_version"])'
python -m streamlit run app.py
```

Otworzyć adres wyświetlony przez Streamlit. Jeżeli brakuje modelu, przed pokazem
wykonać `python -m src.ml.train --data data/processed/cars_clean.csv` w zgodnym
środowisku. Nie podmieniać artefaktów na fixtures i nie trenować podczas wystąpienia.
Trening jest oddzielnym, dłuższym krokiem.

Zestaw referencyjny: `20261209T141845178158Z-fdbf3d3565e0`. Model, metryki i metadane
muszą należeć do jednego przebiegu. Zmiana bibliotek wymaga ponownego treningu.

## Rzeczywiście sprawdzone scenariusze

Nazwy marek i modeli zachowują zapis zbioru danych. W UI Gasoline oznacza Benzyna,
a Electric — Elektryczny. Ceny ogłoszeniowe pochodzą z tych historycznych obserwacji.

| Parametr | A — główny pokaz | B — drugi samochód | C — elektryczny |
|---|---|---|---|
| brand | alfa-romeo | toyota | audi |
| model | 147 | corolla | e-tron |
| year | 2001 | 2002 | 2019 |
| mileage_km | 196000 | 58200 | 60000 |
| engine_capacity_cm3 | 1600 | 1598 | 0 |
| fuel_type | Gasoline | Gasoline | Electric |
| Cena ogłoszeniowa (PLN) | 2900 | 15900 | 288824 |
| Obliczona predykcja (PLN) | 7527,475033 | 14 094,672558 | 330 646,530899 |
| Wyświetlona predykcja (PLN) | 7527 | 14 095 | 330 647 |
| Różnica: predykcja − ogłoszenie (PLN) | +4627,475033 | −1805,327442 | +41 822,530899 |
| Różnica jako % ceny ogłoszenia | +159,5681% | −11,3543% | +14,4803% |

Nie interpretować dużej różnicy w A jako okazji zakupowej. Model nie zna stanu
technicznego ani powodów niskiej ceny. To przydatny przykład ograniczeń sześciu cech.

## Przebieg pokazu

1. Pokazać komunikat o historycznych cenach ofertowych ze stycznia 2022.
2. Wybrać `alfa-romeo` → `147`; wskazać filtrowanie modeli po marce.
3. Wpisać parametry A i kliknąć **Oszacuj cenę**. Wynik: około 7527 zł.
4. Zaznaczyć porównanie i wpisać 2900 zł. Powiedzieć: „Szacunek jest powyżej ceny
   ogłoszenia; procent liczony jest względem ceny ogłoszenia”.
5. Zmienić tylko przebieg z 196 000 na 246 000 km i ponownie kliknąć przycisk.
   Obliczony wynik zmienionego wejścia: **6836,566480 zł**, w UI **6837 zł**.
   To zaobserwowana zmiana dla tego przykładu, nie gwarancja monotoniczności modelu.
6. Jeżeli czas pozwala, przejść do B albo C. Dla Electric pojemność jest
   automatycznie ustawiona na 0 i pole jest wyłączone.
7. Pokazać tabelę pięciu modeli: są to wyniki testowe. Random Forest wybrano wcześniej
   na podstawie CV MAE 10 124,67 zł; test MAE wynosi 9823,32 zł, R² 0,9401.
8. Krótko pokazać walidację: porównanie z ceną 0 zgłasza błąd; nieznane kategorie
   i wartości poza treningowymi zakresami nie są obsługiwane przez publiczne API.
9. Wyjaśnić ograniczenia: historyczne ceny ogłoszeń, brak stanu technicznego,
   możliwe duże błędy, brak gwarancji zgodności z aktualnym rynkiem.

## Weryfikacja i plan awaryjny

Trzy podstawowe scenariusze przeszły przez rzeczywisty formularz przy użyciu
Streamlit AppTest, włącznie z predykcją, porównaniem i odrzuceniem ceny 0.
Sprawdzono także działający serwer Streamlit i odpowiedź HTTP 200 na health check.
Wyniki testów na fixtures nie są wynikami eksperymentu na prawdziwych danych.

W razie problemu z UI pokazać tę tabelę zapisanych rzeczywistych predykcji,
README z metrykami oraz lokalne wykresy reports/ml/model_comparison.png i
reports/ml/residuals.png. Wyraźnie powiedzieć, że to zapis wcześniejszego wykonania.
Można też wykonać pojedynczą predykcję bez interfejsu:

```bash
python - <<'PY'
from src.ml.predict import predict_price

car = dict(brand="alfa-romeo", model="147", year=2001,
           mileage_km=196000, engine_capacity_cm3=1600, fuel_type="Gasoline")
print(f"{predict_price(car):.2f} PLN")
PY
```

Jeżeli również model jest niedostępny lub niezgodny, poprzestać na zapisanych
rzeczywistych wynikach; nie prezentować syntetycznej ceny jako predykcji.
Notebooki nie mają zapisanych outputów wykonania; notebook 02 zawiera tabelę
wcześniejszego rzeczywistego eksperymentu w Markdown. Wykresy nadal wymagają
lokalnych plików PNG.
Odtworzenie danych z oryginalnego Kaggle v1 potwierdzono 9 grudnia: oczyszczony
CSV jest identyczny bajtowo. Instalacja z przypiętych zależności na Pythonie 3.11
pozostaje niezweryfikowana, ponieważ interpreter 3.11 nie jest zainstalowany. Przed wystąpieniem sprawdzić komputer
zespołu, wykonać próbę i zachować gotowy lokalny model oraz wykresy.

Próba zespołowa pozostaje do wykonania:

- Uruchomić aplikację na docelowym komputerze i przejść scenariusze A–C.
- Zmierzyć czas całego wystąpienia oraz demonstracji.
- Sprawdzić dostępność modelu i obu wykresów oraz lokalnej kopii awaryjnej.
