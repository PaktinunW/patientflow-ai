{% set categorical_features = [
    'gender',
    'neighbourhood',
    'age_group',
    'appointment_weekday',
    'appointment_month',
    'scholarship',
    'hypertension',
    'diabetes',
    'alcoholism',
    'handicap',
    'has_chronic_condition',
    'same_day_appointment'
] %}

WITH training_data AS (

    SELECT *
    FROM {{ ref('mart_ml_training_dataset') }}

),

feature_profiles AS (

{% for feature in categorical_features %}

    SELECT
        '{{ feature }}' AS feature_name,

        TO_VARCHAR({{ feature }})
            AS category_value,

        COUNT(*) AS total_appointments,

        SUM(no_show_flag)
            AS total_no_shows,

        COUNT(*) - SUM(no_show_flag)
            AS total_attended,

        ROUND(
            100.0 * COUNT(*) /
            SUM(COUNT(*)) OVER (),
            2
        ) AS distribution_pct,

        ROUND(
            100.0 * AVG(no_show_flag),
            2
        ) AS no_show_rate_pct

    FROM training_data

    GROUP BY {{ feature }}

    {% if not loop.last %}
    UNION ALL
    {% endif %}

{% endfor %}

)

SELECT *
FROM feature_profiles

ORDER BY
    feature_name,
    total_appointments DESC