# zeiban-tariff

A tariff pack for [zeiban](https://github.com/ikenokazuki/zeiban): the 8- and 10-digit codes of one country's tariff schedule, with their descriptions, duty rates and units where the schedule has them. zeiban alone answers up to 6 digits (the HS subheading); with a pack it answers the full code. With the EU pack the 6 digits stay those zeiban picks alone; with the US pack the whole code is ranked as in zeiban 0.7 for English input, so the 6 digits can differ (Japanese input keeps zeiban's own 6 digits) ([how it works](https://github.com/ikenokazuki/zeiban/blob/main/docs/architecture.en.md)).

Install it through zeiban's extras, for example `pip install "zeiban[us]"` or `pip install "zeiban[us,eu]"`, and name the tariff in a request (`{"name": ..., "tariff": "eu"}`). The files go into the `zeiban_tariffs` folder, where zeiban looks for them.

- `zeiban-tariff-us`: the US Harmonized Tariff Schedule (USITC).
- `zeiban-tariff-eu`: the EU Combined Nomenclature and TARIC codes as applied in Northern Ireland (UK Trade Tariff, HMRC; contains public sector information licensed under the Open Government Licence v3.0).
