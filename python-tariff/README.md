# zeiban-tariff

A tariff pack for [zeiban](https://github.com/ikenokazuki/zeiban): the 8- and 10-digit codes of one country's tariff schedule. zeiban itself decides the first 6 digits (the HS subheading); the pack ranks the codes below it and adds their descriptions, duty rates and units where the schedule has them.

Install it through zeiban's extras, for example `pip install "zeiban[us]"` or `pip install "zeiban[us,eu]"`, and name the tariff in a request (`{"name": ..., "tariff": "eu"}`). The files go into the `zeiban_tariffs` folder, where zeiban looks for them.

- `zeiban-tariff-us`: the US Harmonized Tariff Schedule (USITC).
- `zeiban-tariff-eu`: the EU Combined Nomenclature and TARIC codes as applied in Northern Ireland (UK Trade Tariff, HMRC; contains public sector information licensed under the Open Government Licence v3.0).
