SELECT *

FROM {{ ref('mart_business_impact') }}

WHERE assumed_value_per_appointment < 0

    OR potential_gross_appointment_value < 0

    OR potential_gross_appointment_value <>
        recovered_appointments
        * assumed_value_per_appointment

    OR recovered_appointments <>
        ROUND(total_no_shows * reduction_rate, 0)

    OR reduction_rate < 0

    OR reduction_rate > 1