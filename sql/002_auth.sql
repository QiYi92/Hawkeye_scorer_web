SET XACT_ABORT ON;
SET QUOTED_IDENTIFIER ON;
BEGIN TRANSACTION;

IF OBJECT_ID(N'dbo.AuthUsers', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.AuthUsers (
        id uniqueidentifier NOT NULL PRIMARY KEY DEFAULT NEWID(),
        username varchar(32) NOT NULL,
        name_key varchar(32) COLLATE Latin1_General_100_BIN2 NOT NULL UNIQUE,
        password_hash nvarchar(255) NOT NULL,
        role varchar(8) NOT NULL CHECK (role IN ('admin', 'operator')),
        enabled bit NOT NULL DEFAULT 1,
        must_change bit NOT NULL DEFAULT 1,
        temporary_until datetime2(3) NULL,
        avatar_key varchar(12) NULL
    );
END;

IF OBJECT_ID(N'dbo.AuthSessions', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.AuthSessions (
        token_hash binary(32) NOT NULL PRIMARY KEY,
        user_id uniqueidentifier NOT NULL REFERENCES dbo.AuthUsers(id),
        issued_at datetime2(3) NOT NULL DEFAULT SYSUTCDATETIME(),
        last_active datetime2(3) NOT NULL DEFAULT SYSUTCDATETIME(),
        expires_at datetime2(3) NOT NULL DEFAULT DATEADD(hour, 8, SYSUTCDATETIME()),
        revoked_at datetime2(3) NULL
    );
    CREATE INDEX IX_AuthSessions_user ON dbo.AuthSessions(user_id);
    CREATE INDEX IX_AuthSessions_expiry ON dbo.AuthSessions(expires_at);
END;

IF OBJECT_ID(N'dbo.AuthThrottle', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.AuthThrottle (
        scope_key varchar(100) COLLATE Latin1_General_100_BIN2 NOT NULL,
        window_start datetime2(0) NOT NULL,
        attempts int NOT NULL CHECK (attempts >= 0),
        reported bit NOT NULL DEFAULT 0,
        CONSTRAINT PK_AuthThrottle PRIMARY KEY (scope_key, window_start)
    );
    CREATE INDEX IX_AuthThrottle_window ON dbo.AuthThrottle(window_start);
END;

IF OBJECT_ID(N'dbo.AuthAudit', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.AuthAudit (
        id bigint IDENTITY NOT NULL PRIMARY KEY,
        occurred_at datetime2(3) NOT NULL DEFAULT SYSUTCDATETIME(),
        subject varchar(32) NULL,
        event varchar(32) NOT NULL,
        outcome varchar(12) NOT NULL,
        correlation_id uniqueidentifier NOT NULL
    );
    CREATE INDEX IX_AuthAudit_time ON dbo.AuthAudit(occurred_at);
END;

COMMIT TRANSACTION;
