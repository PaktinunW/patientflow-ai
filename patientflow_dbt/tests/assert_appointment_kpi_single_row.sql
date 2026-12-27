SELECT COUNT(*) AS row_count
FROM {{ ref('mart_appointment_kpis') }}
HAVING COUNT(*) <> 1