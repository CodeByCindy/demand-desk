"""Project notes the agent can search. Written from what this project's data sources actually provide; not quotes from CAISO."""
DOCS = [
 ('data-caiso', 'CAISO demand data',
  'CAISO OASIS publishes hourly electricity demand in megawatts (MW) for large grid reporting areas: the whole California ISO grid, the PG&E area, the Southern California Edison area, the San Diego Gas and Electric area, and LADWP. '
  'It publishes both actual demand and forecasts: day-ahead (DAM), two-day-ahead (2DA) and seven-day-ahead (7DA). It does not publish demand by city or by county.'),
 ('data-city-limit', 'Why city demand cannot be forecast',
  'No public source reports hourly or daily electricity demand for a single city, so this agent cannot forecast which city has the highest demand today. City level figures exist only as historical consumption: the UCLA and BayREN Bay Area Energy Atlas '
  '(PG&E-metered electricity, 2015 to 2021, by city) and California Energy Commission tables by county (1990 to 2024) and by utility (2008 to 2024). '
  'The agent can forecast a grid area such as the PG&E area, which covers most of the Bay Area, and can show historical city rankings from the city data separately.'),
 ('data-city-utilities', 'City-run utilities',
  'Some Bay Area cities buy power from their own city-run utility instead of PG&E, for example Palo Alto, Santa Clara (Silicon Valley Power), Alameda and Healdsburg. A utility area total is therefore not a city total, and a city may sit outside the PG&E area numbers.'),
 ('data-cec', 'California Energy Commission consumption tables',
  'The California Energy Commission publishes annual electricity consumption by county from 1990 to 2024 and monthly consumption by utility from 2008 to 2024, in gigawatt hours (GWh). These are past totals. 2025 and later are not published yet and must not be estimated.'),
 ('method-forecast', 'How the forecast is made',
  'The forecast for a day is a weighted average of the same hour on the same weekday over the last four weeks, with newer weeks weighted more. '
  'The shaded range comes from the errors this method made on the last 21 days, so about 80 percent of recent hours landed inside it.'),
 ('method-holidays', 'Holidays and unusual days',
  'Holidays such as Thanksgiving, Christmas, July 4 and Labor Day lower demand like a weekend. The method matches a holiday with earlier Sundays and holidays. Days around holidays, heat waves and cold snaps are where forecasts miss most.'),
 ('method-weather', 'Temperature is not used',
  'Temperature drives air conditioning and heating demand, but this version does not use it because long past temperature records are not part of the approved data sources. Adding weather is the main way the forecast could improve, and it would need to be tested against the same accuracy measures.'),
 ('glossary', 'Units and terms',
  'MW (megawatts) measure demand at one moment. GWh (gigawatt hours) measure energy used over a period; 1 GWh equals 1,000 MWh. A peak is the highest hourly demand in a day. A TAC area is a CAISO transmission access charge area, used here as the grid reporting area.'),
 ('accuracy', 'Reading the accuracy numbers',
  'Hourly error is the average percent gap between forecast and actual demand across hours. The comparison baseline is simply repeating the same day last week. A method that does not beat that baseline adds little. Peak hour within one hour measures whether the busiest hour was predicted well.'),
 ('city-ranking', 'City rankings and how stable they are',
  'The city view ranks Bay Area cities by past PG&E-metered electricity use for one building category and year (2015 to 2021). Categories are never added together because many city figures are masked for privacy and there is no published all-category total. '
  'Rankings change very little from year to year: the single-family order in 2021 matches 2020 almost exactly. Masked or incomplete cities are left out, not shown as zero.'),
 ('city-scaled-estimate', 'Scaled-to-date city estimate',
  'The city view can scale each city\'s average daily use by how the grid forecast for the chosen day compares with recent days. This changes the size of the numbers but never the order of the cities, and it is an estimate, not a measured or forecast city figure. It needs a CAISO published forecast for that day.'),
]
