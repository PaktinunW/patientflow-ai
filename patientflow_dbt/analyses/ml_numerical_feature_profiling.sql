{% set relation = ref('mart_ml_training_dataset') %}

{% set numerical_features = [
    'age',
    'waiting_days',
    'scheduled_hour',
    'appointment_month',
    'scholarship',
    'hypertension',
    'diabetes',
    'alcoholism',
    'handicap',
    'chronic_condition_count',
    'has_chronic_condition',
    'same_day_appointment'
] %}

WITH training_data AS (

    SELECT *
    FROM {{ relation }}

)

{% for feature in numerical_features %}

SELECT
    '{{ feature }}' AS feature_name,

    COUNT({{ feature }}) AS total_records,

    COUNT(DISTINCT {{ feature }})
        AS distinct_values,

    MIN({{ feature }}) AS min_value,

    MAX({{ feature }}) AS max_value,

    ROUND(AVG({{ feature }}), 2)
        AS mean_value,

    ROUND(MEDIAN({{ feature }}), 2)
        AS median_value,

    ROUND(STDDEV({{ feature }}), 2)
        AS std_deviation,

    ROUND(
        PERCENTILE_CONT(0.25)
        WITHIN GROUP (ORDER BY {{ feature }}),
        2
    ) AS q1,

    ROUND(
        PERCENTILE_CONT(0.75)
        WITHIN GROUP (ORDER BY {{ feature }}),
        2
    ) AS q3

FROM training_data

{% if not loop.last %}
UNION ALL
{% endif %}

{% endfor %}
