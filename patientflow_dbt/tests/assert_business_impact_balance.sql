SELECT *

FROM {{ ref('mart_business_impact') }}

WHERE total_appointments <>
        total_no_shows + total_attended

    OR total_appointments <>
        projected_no_shows + projected_attended

    OR projected_no_shows <>
        total_no_shows - recovered_appointments

    OR projected_attended <>
        total_attended + recovered_appointments

    OR recovered_appointments < 0

    OR recovered_appointments > total_no_shows

    OR projected_no_shows < 0

    OR projected_attended < 0