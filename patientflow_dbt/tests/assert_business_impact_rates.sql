SELECT *

FROM {{ ref('mart_business_impact') }}

WHERE total_appointments <= 0

    OR baseline_no_show_rate_pct < 0

    OR baseline_no_show_rate_pct > 100

    OR projected_no_show_rate_pct < 0

    OR projected_no_show_rate_pct > 100

    OR projected_no_show_rate_pct >
        baseline_no_show_rate_pct

    OR ABS(
        baseline_no_show_rate_pct -
        ROUND(
            100.0 * total_no_shows
            / NULLIF(total_appointments, 0),
            2
        )
    ) > 0.01

    OR ABS(
        projected_no_show_rate_pct -
        ROUND(
            100.0 * projected_no_shows
            / NULLIF(total_appointments, 0),
            2
        )
    ) > 0.01