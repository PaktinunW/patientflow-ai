WITH baseline AS (

    SELECT
        COUNT(*) AS total_appointments,
        SUM(no_show_flag) AS total_no_shows,
        COUNT(*) - SUM(no_show_flag) AS total_attended

    FROM {{ ref('fct_appointments') }}

),

scenarios AS (

    SELECT
        column1 AS scenario_order,
        column2 AS scenario_name,
        column3 AS reduction_rate

    FROM VALUES
        (1, 'Conservative', 0.05),
        (2, 'Moderate', 0.10),
        (3, 'Optimistic', 0.20)

),

simulation AS (

    SELECT
        s.scenario_order,
        s.scenario_name,
        s.reduction_rate,

        b.total_appointments,
        b.total_no_shows,
        b.total_attended,

        ROUND(
            100.0 * b.total_no_shows
            / NULLIF(b.total_appointments, 0),
            2
        ) AS baseline_no_show_rate_pct,

        ROUND(
            b.total_no_shows * s.reduction_rate,
            0
        ) AS recovered_appointments,

        150 AS assumed_value_per_appointment

    FROM baseline b
    CROSS JOIN scenarios s

),

business_impact AS (

    SELECT
        *,

        total_no_shows - recovered_appointments
            AS projected_no_shows,

        total_attended + recovered_appointments
            AS projected_attended,

        ROUND(
            100.0 *
            (total_no_shows - recovered_appointments)
            / NULLIF(total_appointments, 0),
            2
        ) AS projected_no_show_rate_pct,

        recovered_appointments
            * assumed_value_per_appointment
            AS potential_gross_appointment_value

    FROM simulation

)

SELECT *
FROM business_impact