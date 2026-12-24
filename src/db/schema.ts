import {
  bigint,
  boolean,
  index,
  jsonb,
  pgTable,
  primaryKey,
  text,
  timestamp,
} from 'drizzle-orm/pg-core';
import type { CatConfig, PaipuRecord, UserStats } from '../shared/types.ts';

export const users = pgTable(
  'users',
  {
    id: text('id').primaryKey(),
    uid: text('uid').unique(), // Firebase Auth UID when linked
    username: text('username').notNull(),
    usernameLower: text('username_lower').notNull().unique(),
    passwordSalt: text('password_salt').notNull(),
    passwordHash: text('password_hash').notNull(),
    catConfig: jsonb('cat_config').$type<CatConfig>().notNull(),
    stats: jsonb('stats').$type<UserStats>().notNull(),
    isAdmin: boolean('is_admin').notNull().default(false),
    isGuest: boolean('is_guest').notNull().default(false),
    isFirebase: boolean('is_firebase').notNull().default(false),
    createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
  },
  (table) => [index('users_is_guest_idx').on(table.isGuest)],
);

export const inviteCodes = pgTable('invite_codes', {
  code: text('code').primaryKey(),
  used: boolean('used').notNull().default(false),
  isPreset: boolean('is_preset').notNull().default(false),
  usedBy: text('used_by'),
  usedAt: timestamp('used_at', { withTimezone: true }),
  createdAt: timestamp('created_at', { withTimezone: true }).defaultNow().notNull(),
});

export const sessions = pgTable(
  'sessions',
  {
    token: text('token').primaryKey(),
    userId: text('user_id')
      .notNull()
      .references(() => users.id, { onDelete: 'cascade' }),
    createdAt: bigint('created_at', { mode: 'number' }).notNull(),
    expiresAt: bigint('expires_at', { mode: 'number' }).notNull(),
  },
  (table) => [
    index('sessions_user_id_idx').on(table.userId),
    index('sessions_expires_at_idx').on(table.expiresAt),
  ],
);

export const paipuRecords = pgTable(
  'paipu_records',
  {
    id: text('id').notNull(),
    userId: text('user_id')
      .notNull()
      .references(() => users.id, { onDelete: 'cascade' }),
    createdAt: bigint('created_at', { mode: 'number' }).notNull(),
    payload: jsonb('payload').$type<PaipuRecord>().notNull(),
  },
  (table) => [
    primaryKey({ columns: [table.userId, table.id] }),
    index('paipu_records_user_created_idx').on(table.userId, table.createdAt),
  ],
);
