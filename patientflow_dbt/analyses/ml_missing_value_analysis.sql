{% set relation = ref('mart_ml_training_dataset') %}

{% if execute %}
    {% set columns = adapter.get_columns_in_relation(relation) %}
{% else %}
    {% set columns = [] %}
{% endif %}

WITH training_data AS (

    SELECT *
    FROM {{ relation }}

)

{% for column in columns %}

SELECT
    '{{ column.name }}' AS column_name,
    '{{ column.data_type }}' AS data_type,
    COUNT(*) AS total_records,
    COUNT({{ adapter.quote(column.name) }}) AS non_null_records,
    COUNT(*) - COUNT({{ adapter.quote(column.name) }}) AS missing_records,

    ROUND(
        100.0 * (
            COUNT(*) - COUNT({{ adapter.quote(column.name) }})
        ) / NULLIF(COUNT(*), 0),
        2
    ) AS missing_pct

FROM training_data

{% if not loop.last %}
UNION ALL
{% endif %}

{% endfor %}