"""PostgreSQL account, session, and login controls."""
from uuid import uuid4

from .auth_store import digest
from .postgres_store import PostgresStore

SESSION_FILTER = '''
    s.token_hash = %s AND u.enabled AND s.revoked_at IS NULL
    AND s.expires_at > statement_timestamp()
    AND s.last_active > statement_timestamp() - interval '30 minutes'
    AND (NOT u.must_change OR u.temporary_until > statement_timestamp())
'''
SESSION = '''
    FROM auth_sessions AS s JOIN auth_users AS u ON u.id = s.user_id
    WHERE
''' + SESSION_FILTER


def audit(cursor, subject, event, outcome, correlation=None):
    cursor.execute('INSERT INTO auth_audit (subject, event, outcome, correlation_id) VALUES (%s, %s, %s, %s)',
                   (subject, event, outcome, correlation or uuid4()))


def revoke_account(cursor, account_id):
    cursor.execute('UPDATE auth_sessions SET revoked_at = statement_timestamp() '
                   'WHERE user_id = %s AND revoked_at IS NULL', (account_id,))


def release_account_attempt(cursor, name, bucket):
    cursor.execute('UPDATE auth_throttle SET attempts = attempts - 1 '
                   'WHERE scope_key = %s AND window_start = %s AND attempts > 0', ('account:' + name, bucket))


class PostgresAuthStore(PostgresStore):
    def reserve_login(self, name, ip, correlation):
        with self.cursor() as cursor:
            now = cursor.execute('SELECT statement_timestamp()').fetchone()[0]
            for key, minutes, limit in (('ip:' + ip, 1, 20), ('account:' + name, 15, 5)):
                bucket = now.replace(minute=now.minute // minutes * minutes, second=0, microsecond=0)
                row = cursor.execute('''
                    INSERT INTO auth_throttle (scope_key, window_start, attempts) VALUES (%s, %s, 1)
                    ON CONFLICT (scope_key, window_start) DO UPDATE SET attempts = auth_throttle.attempts + 1
                    WHERE auth_throttle.attempts < %s RETURNING attempts
                ''', (key, bucket, limit)).fetchone()
                if row is None:
                    cursor.execute('UPDATE auth_throttle SET reported = true '
                                   'WHERE scope_key = %s AND window_start = %s AND NOT reported', (key, bucket))
                    if cursor.rowcount:
                        audit(cursor, name or None, 'login_throttled', 'denied', correlation)
                    return None, minutes * 60 - (now.minute % minutes) * 60 - now.second
            return bucket, None

    def credentials(self, name):
        with self.cursor() as cursor:
            return cursor.execute('SELECT id, password_hash FROM auth_users WHERE name_key = %s', (name,)).fetchone()

    def record_failure(self, name, event, correlation):
        with self.cursor() as cursor:
            audit(cursor, name or None, event, 'denied', correlation)

    def issue(self, account, name, bucket, token, previous, correlation):
        with self.cursor() as cursor:
            user = cursor.execute('''
                SELECT id FROM auth_users WHERE id = %s AND password_hash = %s AND enabled
                AND (NOT must_change OR temporary_until > statement_timestamp()) FOR UPDATE
            ''', (account.id, account.password_hash)).fetchone()
            if not user:
                audit(cursor, name, 'login', 'denied', correlation)
                return False
            if previous:
                cursor.execute('UPDATE auth_sessions SET revoked_at = statement_timestamp() '
                               'WHERE token_hash = %s AND revoked_at IS NULL', (digest(previous),))
            cursor.execute('INSERT INTO auth_sessions (token_hash, user_id) VALUES (%s, %s)',
                           (digest(token), user.id))
            release_account_attempt(cursor, name, bucket)
            audit(cursor, name, 'login', 'success', correlation)
            return True

    def session(self, token):
        with self.cursor() as cursor:
            return cursor.execute('SELECT u.id, u.username, u.name_key, u.role, u.avatar_key, u.must_change ' + SESSION,
                                  (digest(token),)).fetchone()

    def activity(self, token):
        with self.cursor() as cursor:
            cursor.execute('UPDATE auth_sessions AS s SET last_active = statement_timestamp() FROM auth_users AS u '
                           'WHERE u.id = s.user_id AND ' + SESSION_FILTER +
                           " AND s.last_active <= statement_timestamp() - interval '1 minute'", (digest(token),))

    def logout(self, token, name, correlation):
        with self.cursor() as cursor:
            cursor.execute('UPDATE auth_sessions SET revoked_at = statement_timestamp() '
                           'WHERE token_hash = %s AND revoked_at IS NULL', (digest(token),))
            if cursor.rowcount:
                audit(cursor, name, 'logout', 'success', correlation)

    def change_password(self, account, token, password_hash, bucket, correlation):
        with self.cursor() as cursor:
            current = cursor.execute(
                'SELECT id FROM auth_users WHERE id = %s AND enabled AND password_hash = %s FOR UPDATE',
                (account.id, account.password_hash),
            ).fetchone()
            if not current or not cursor.execute('SELECT u.id ' + SESSION + ' AND u.id = %s',
                                                  (digest(token), account.id)).fetchone():
                return False
            cursor.execute('UPDATE auth_users SET password_hash = %s, must_change = false, temporary_until = NULL '
                           'WHERE id = %s', (password_hash, account.id))
            revoke_account(cursor, account.id)
            release_account_attempt(cursor, account.name_key, bucket)
            audit(cursor, account.name_key, 'password_change', 'success', correlation)
            return True

    def password_record(self, account_id):
        with self.cursor() as cursor:
            return cursor.execute('SELECT id, name_key, password_hash FROM auth_users WHERE id = %s',
                                  (account_id,)).fetchone()


def manage(store, command, username, role, password_hash):
    key = username.lower()
    with store.cursor() as cursor:
        # Serialize administrative changes so concurrent commands cannot disable the last two administrators.
        cursor.execute('LOCK TABLE auth_users IN SHARE ROW EXCLUSIVE MODE')
        account = cursor.execute('SELECT id, enabled, role FROM auth_users WHERE name_key = %s FOR UPDATE',
                                 (key,)).fetchone()
        if command == 'create':
            if account:
                raise ValueError('账号已存在')
            cursor.execute('''
                INSERT INTO auth_users (username, name_key, password_hash, role, temporary_until)
                VALUES (%s, %s, %s, %s, statement_timestamp() + interval '24 hours')
            ''', (username, key, password_hash, role))
        else:
            if not account:
                raise ValueError('账号不存在')
            removes_admin = command == 'disable' or (command == 'role' and role != 'admin')
            if account.enabled and account.role == 'admin' and removes_admin:
                count = cursor.execute("SELECT COUNT(*) FROM auth_users WHERE role = 'admin' AND enabled").fetchone()[0]
                if count <= 1:
                    raise ValueError('至少保留一个启用的管理员')
            if command == 'reset':
                cursor.execute('''
                    UPDATE auth_users SET password_hash = %s, must_change = true,
                        temporary_until = statement_timestamp() + interval '24 hours' WHERE id = %s
                ''', (password_hash, account.id))
            elif command == 'role':
                cursor.execute('UPDATE auth_users SET role = %s WHERE id = %s', (role, account.id))
            else:
                cursor.execute('UPDATE auth_users SET enabled = %s WHERE id = %s', (command == 'enable', account.id))
            revoke_account(cursor, account.id)
        audit(cursor, key, 'account_' + command, 'success')


def cleanup(store):
    with store.cursor() as cursor:
        cursor.execute('''
            DELETE FROM auth_sessions WHERE expires_at <= statement_timestamp()
            OR revoked_at IS NOT NULL OR last_active <= statement_timestamp() - interval '30 minutes'
        ''')
        cursor.execute("DELETE FROM auth_throttle WHERE window_start <= statement_timestamp() - interval '1 day'")
        cursor.execute("DELETE FROM auth_audit WHERE occurred_at <= statement_timestamp() - interval '90 days'")
