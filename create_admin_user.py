from airflow.www.app import cached_app

app = cached_app()
sm = app.appbuilder.sm
role = sm.find_role('Admin')

if not sm.find_user('airflow'):
    sm.add_user('airflow', 'Admin', 'User', 'admin@example.com', role, 'airflow')
    print('User created')
else:
    print('User already exists')